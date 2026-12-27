"""Linear optical scattering with delayed spaces and moving mirror boundaries."""

from sim import *
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

C = 299792458.0
K = 2 * np.pi / 1.064e-6
HV = 6.62607015e-34 * C / 1.064e-6
arms = ["MB2_3_l", "MB1_3_r", "MB2_3_u", "MB2_2_d"]
fil = ["MB3_3_u", "MB3_2_d"]
sq = "L_3_4"


class Net:
    def __init__(self, a, mobile=None):
        self.a = a
        O = [l for l in a if l[0] in ("l", "sq", "m1", "bs1", "dbs")]
        self.ns = ns = {}
        self.idx = idx = {}
        self.labels = []
        for l in O:
            nodes = l[-dict(m1=2, bs1=4, dbs=4, l=1, sq=1)[l[0]] :]
            idx[l[1]] = np.arange(len(ns), len(ns) + len(nodes))
            for node in nodes:
                assert node not in ns
                ns[node] = len(ns)
                self.labels.append(l[1])
        self.n = n = len(ns)
        self.masses = {
            l[1]: float(l[3])
            for l in a
            if l[0] == "attr" and l[2] == "mass" and (mobile == None or l[1] in mobile)
        }
        m = len(self.masses)
        self.S = S = np.zeros((n, n), complex)
        self.p = p = np.full(n, n)
        self.L = L = np.zeros(n)
        self.sign = sg = np.zeros(n)
        self.loss = loss = np.zeros(n)
        self.pump = lz = np.zeros(n, complex)
        self.sq = {}
        self.mu = np.array(list(self.masses.values()))
        gw = {
            l[2]: float(l[6]) * np.cos(float(l[5]) * np.pi / 180)
            for l in a
            if l[0] == "fsig"
        }
        for l in a:
            if l[0] != "s":
                continue
            i, j = [ns.get(x, n) for x in l[-2:]]
            for u, v in ((i, j), (j, i)):
                if u < n:
                    p[u] = v
                    L[u] = float(l[2])
                    sg[u] = gw.get(l[1], 0)
        self.J = J = np.zeros((m, n))
        for l in O:
            kind, name = l[:2]
            I = idx[name]
            if kind == "l":
                lz[I] = np.sqrt(float(l[2])) * np.exp(1j * np.deg2rad(float(l[4])))
            elif kind == "sq":
                self.sq[I[0]] = (float(l[3]), np.deg2rad(float(l[4]) + 90))
            elif kind == "dbs":
                S[I[[2, 0, 3, 1]], I] = 1
            else:
                t, e, ph = map(float, l[2:5])
                loss[I] = e
                ang = 1 if kind == "m1" else np.cos(np.deg2rad(float(l[5])))
                r = np.sqrt(max(0, 1 - t - e)) * np.exp(2j * np.deg2rad(ph) * ang)
                if kind == "m1":
                    S[I, I] = r, r.conjugate()
                    S[I, I[::-1]] = 1j * np.sqrt(t)
                    if name in self.masses:
                        J[list(self.masses).index(name), I] = 1, -1
                else:
                    S[I, I[[1, 0, 3, 2]]] = r, r, r.conjugate(), r.conjugate()
                    S[I, I[[2, 3, 0, 1]]] = 1j * np.sqrt(t)
                    if name in self.masses:
                        J[list(self.masses).index(name), I] = ang * np.array(
                            [1.0, 1.0, -1.0, -1.0]
                        )
        self.P = P = np.eye(n + 1)[p, :n]
        self.b = b = np.linalg.solve(np.eye(n) - S @ P, lz)
        self.inc = A = P @ b
        self.D = D = (2j * K * S.diagonal() * A)[:, None] * J.T
        # A beamsplitter reflects between distinct ports, so its displacement
        # derivative comes from those reflection entries rather than S.diagonal.
        for l in O:
            if l[0] == "bs1" and l[1] in self.masses:
                ii = idx[l[1]]
                jj = list(self.masses).index(l[1])
                ir = ii[[1, 0, 3, 2]]
                self.D[ii, jj] = 2j * K * S[ii, ir] * A[ir] * J[jj, ii]
        w = np.zeros(n)
        for l in a:
            if l[0] == "s" and l[-1] in ("AtPD1", "AtPD2"):
                w[ns[l[-2]]] = 1 if l[-1] == "AtPD1" else -1
        self.w = w
        # unknown outgoing sidebands and displacements (nm). scale mechanical rows.
        self.size = 2 * n + m
        self.R = np.r_[w * b.conj(), w * b, np.zeros(m)]
        self.dely = np.r_[L, L, np.zeros(m)] / C
        self.x0 = 1.0e-9
        self.unit = 1 / (self.x0 * self.mu * (2 * np.pi * 20) ** 2)
        F = J * b.conj() / C * self.unit[:, None]
        G = J * A.conj() / C * self.unit[:, None]
        self.F = F
        self.G = G
        self.M0 = np.block(
            [
                [np.eye(n), np.zeros_like(S), -D * self.x0],
                [np.zeros_like(S), np.eye(n), -D.conj() * self.x0],
                [F, F.conj(), np.zeros((m, m))],
            ]
        )
        self.M1 = np.block(
            [
                [-S @ P, np.zeros_like(S), D * 0],
                [np.zeros_like(S), -S.conj() @ P, D * 0],
                [G @ P, G.conj() @ P, np.zeros((m, m))],
            ]
        )
        self.M2 = np.zeros_like(self.M0)
        self.M2[2 * n :, 2 * n :] = np.eye(m) / (2 * np.pi * 20) ** 2
        self.drag = np.zeros(m)
        for l in a:
            if l[0] == "attr" and l[2] == "zmech" and l[1] in self.masses:
                t = next(r for r in a if r[:2] == ["tf", l[3]])
                k = list(self.masses).index(l[1])
                self.M0[2 * n + k, 2 * n + k] = (float(t[5]) / 20) ** 2
                self.drag[k] = float(t[5]) / 20 / float(t[6])
        self.mat = csc_matrix(self.M0 + self.M1 + self.M2)
        row, col = self.mat.nonzero()
        self.mat = csc_matrix(
            (np.ones_like(row, complex), (row, col)), shape=self.mat.shape
        )
        col = np.repeat(np.arange(self.size), np.diff(self.mat.indptr))
        row = self.mat.indices
        self.mm = [u[row, col] for u in (self.M0, self.M1, self.M2)]
        self.delays = self.dely[col]
        self.vac = np.sqrt(loss)
        self.vac[[idx[l[1]][0] for l in O if l[0] in ("l", "sq")]] = 1
        self.free = np.where(p == n)[0]

    def matrix(self, s):
        U, V, W = self.mm
        self.mat.data = U + V * np.exp(-s * self.delays) + W * s * s
        self.mat.data[self.mm[2] != 0] += self.drag * s / (2 * np.pi * 20)
        return self.mat

    def response(self, f, detail=False):
        n = self.n
        s = 2j * np.pi * f
        lu = splu(self.matrix(s))
        r = lu.solve(self.R, "T") * np.exp(-s / C)
        return self.detection(f, r, detail)

    def detection(self, f, r, detail=False):
        n = self.n
        s = 2j * np.pi * f
        x, y, z = r[:n], r[n : 2 * n], r[2 * n :]
        ia = x @ self.S - z @ self.G
        ib = y @ self.S.conj() - z @ self.G.conj()
        u = (
            1j
            * K
            * self.sign
            * self.L
            / 2
            * np.exp(-s * self.L / (2 * C))
            * np.sinc(f * self.L / C)
        )
        h = ia @ (u * self.inc) - ib @ (u * self.inc.conj())
        amp = (
            (x * abs(self.pump)) @ self.pump + (y * abs(self.pump)) @ self.pump.conj()
        ) * 2e-9
        if getattr(self, "fractional", False):
            amp = (x @ self.pump + y @ self.pump.conj()) * 2e-9
        fr = (x @ self.pump - y @ self.pump.conj()) * 1e-8

        def pair(a, b):
            return abs(a + b) ** 2 + abs(a - b) ** 2

        q = pair(x, y) * self.vac**2
        q[self.free] += pair(ia[self.free], ib[self.free])
        anti = 0
        for k, (db, t) in self.sq.items():
            R = 10 ** (db / 10)
            l = x[k] * np.exp(1j * t)
            m = y[k] * np.exp(-1j * t)
            if self.labels[k] == sq:
                anti = R * abs(l - m) ** 2
            q[k] = abs(l + m) ** 2 / R + abs(l - m) ** 2 * R
        if detail:
            return locals()
        return (
            h,
            np.sqrt(0.5 * HV * q.sum()),
            abs(amp),
            abs(fr),
            np.sqrt(0.5 * HV * anti),
        )

    def spectrum(self, fs):
        H, q, amp, fr, anti = np.array([self.response(f) for f in fs]).T
        noise = np.sqrt(abs(q) ** 2 + abs(amp) ** 2 + abs(fr) ** 2)
        return dict(
            f=np.array(fs),
            q=q.real,
            H=H,
            amp=amp.real,
            freq=fr.real,
            anti=anti.real,
            noise=noise,
            strain=noise / abs(H),
        )
