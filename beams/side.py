import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres
import budget as b
from scipy.linalg import block_diag


def dm(x, D):
    return np.fft.fft(np.fft.ifft(x, axis=0) * D, axis=0)


def inn(u, x):
    return np.sum(u.conj() * x)


def mag(x):
    return np.sqrt(inn(x, x).real)


t, r = np.sqrt(b.TITM), np.sqrt(1 - b.TITM)


def dag(Y):
    return Y.T.conj()


U = np.array([[1, 1j], [1, -1j]]) / np.sqrt(2)
K = block_diag(dag(U), dag(U))


def delay(f):
    return np.exp(-2j * np.pi * f * b.L / b.C)


class Spatial:
    def B(self, x):
        return (
            self.d.b
            * self.alpha
            * dm(self.d.P(dm(self.d.P(dm(x, self.d0)), self.d2)), self.d0)
        )

    def resolvent(self, z):
        rho = self.d.R * z * self.alpha
        pre = []
        for ix, B, F, D in self.blocks:
            G = np.linalg.solve(
                np.eye(D.shape[1]) - rho * (F @ F), rho * F * D[:, None, :]
            )
            pre.append((ix, B, G))

        def green(x):
            y = x.copy()
            for ix, B, G in pre:
                tmp = np.einsum("mnr,mn->mr", B, x[ix])
                y[ix] += np.einsum("mnr,mr->mn", B, np.einsum("mij,mj->mi", G, tmp))
            return y

        v = self.v
        y = green(v)
        for i in range(12):
            dy = v - y + r * z * self.B(y)
            if mag(dy) < 1e-11:
                break
            y += green(dy)
        else:

            def op(q):
                x = q.reshape(v.shape)
                return green(x - r * z * self.B(x)).ravel()

            y, rc = gmres(
                LinearOperator((v.size, v.size), matvec=op, dtype=complex),
                green(v).ravel(),
                rtol=1.0e-12,
                restart=18,
                maxiter=6,
            )
            y = y.reshape(v.shape)
            dy = v - y + r * z * self.B(y)
        self.errors.append(mag(dy))
        assert mag(dy) < 1.0e-9
        return y

    def side(self, f):
        z = delay(f) ** 2
        v, w, u = self.v, self.w, self.u
        gv = self.resolvent(z)
        gu = (u - z * t * gv / self.y) / (1 - z)
        gs = (gu - u) / (r * z)
        a = np.array([np.sum(w * (t * t * gv - v)) / r, t * inn(u, gv)])
        s = np.array([t * np.sum(w * gs), r * inn(u, gs)])
        ox = t / r * np.sum(w * (gu - u))
        V = np.array([[1.0, ox], [ox.conjugate(), 2 * inn(u, gu).real - 1]]) - np.outer(
            a, a.conj()
        )
        return a, s, V


def quadratures(mod, f):
    ap, sp, Vp = mod.side(f)
    an, sn, Vn = mod.side(-f)
    A = K @ np.stack([np.diag([p, n.conj()]) for p, n in zip(ap, an)]).reshape(4, 2) @ U
    S = K @ (1j * np.stack((sp, -sn.conj()), axis=1).ravel()) / np.sqrt(2)
    V = np.zeros((4, 4), complex)
    V[::2, ::2] = Vp
    V[1::2, 1::2] = Vn.conj()
    return A, S, K @ V @ dag(K)


def motion(q, f, P, force=1.0):
    A, S, V = q
    D = delay(f)
    G = -16 * b.K0 * P / (b.MASS * b.C * (2 * np.pi * f) ** 2) * D**2 * force
    h = 2 * b.K0 * np.sqrt(P) * D * b.L / np.sqrt(2) * np.sinc(2 * f * b.L / b.C)
    C = np.eye(4, dtype=complex)
    C[:, 2] += S * G / (1 - S[2] * G)
    return (C @ A)[:2], (C @ V @ dag(C))[:2, :2], (C @ S)[:2] * h


mix = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
Tpr = 0.023
Lpr = 57.6


def recycled(arms, f, T=Tpr, both=False):
    # Fields at arm entrances are x=F y + A in, y=R x + n. Output ports in order D, C, SEC.
    X = np.kron(mix, np.eye(2))
    R = X @ block_diag(*(a[0] for a in arms)) @ X.T
    V = X @ block_diag(*(a[1] for a in arms)) @ X.T
    s = X @ np.r_[arms[0][2], -arms[1][2]] / np.sqrt(2)
    rs, ts = np.sqrt(1 - b.SRM), np.sqrt(b.SRM)
    ls = b.SEC0 * 1.0e-6
    E = np.exp(-2j * np.pi * f * b.LSEC / b.C)
    Ep = np.exp(-2j * np.pi * f * Lpr / b.C)
    Z = E * np.sqrt(1 - ls)
    F = np.kron(np.diag([-rs * E * Z, np.sqrt(1 - T) * Ep**2]), np.eye(2))
    A = np.kron(
        np.array([[ts * E, 0.0, -rs * E * np.sqrt(ls)], [0.0, np.sqrt(T) * Ep, 0.0]]),
        np.eye(2),
    )
    B = ts * Z * np.linalg.inv(np.eye(4) - R @ F)[:2]
    c = B @ R @ A + np.kron([[rs, 0.0, ts * np.sqrt(ls)]], np.eye(2))
    other = c[:, 2:] @ dag(c[:, 2:]) + B @ V @ dag(B)
    if both:
        return c[:, :2], other, B @ s
    return c[1, :2], other[1, 1].real, (B @ s)[1]


def estimate(f, D, inj=0.0, out=0.0, beta=0.0):
    d, n, h = D
    ti, to = b.TIN * (1 - inj), b.TOUT * (1 - out)
    va, vs = b.squeeze()
    u, v = b.filter_pair(f, *b.FC)
    x, y = d[0] * u + d[1] * v, d[1] * u - d[0] * v
    if beta:
        x, y = x * np.cos(beta) + y * np.sin(beta), y * np.cos(beta) - x * np.sin(beta)
    N0 = to * (n + mag(d) ** 2) + 1 - to
    N = N0 + to * ti * ((va - 1) * abs(x) ** 2 + (vs - 1) * abs(y) ** 2)
    return (
        np.sqrt(b.VAC2 * N / to) / abs(h),
        10 * np.log10(N0 / N),
        np.sqrt(to) * abs(h),
        N0,
    )
