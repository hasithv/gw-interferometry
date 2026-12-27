"""Recreate the final C3 to C5 local search on the retained acoustic windows."""

from spatial import *
from budget import TITM
from scipy.linalg import eigh, eig
import time


def load(n):
    with (data / n).open() as f:
        return list(csv.DictReader(f))


def save(n, rows):
    with (data / n).open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


D = data


def setup(n=66, m=19):
    g = split_grid(n)
    d, B = g.basis()
    d = d[:m]
    B = B[:, :m]
    s = surface("H7")(g.r)
    W = s[:, 1] * np.exp(1j * (k * s[:, 0] - g.hc)) * g.weight
    x = B.conj().T @ W
    x *= np.exp(-0.5j * np.angle(x @ x))
    return g, d, B, x.real / norm(x.real)


rho = np.sqrt((1 - TITM) * (1 - 75e-6))


class Search:
    def __init__(self, n=64, m=19):
        g, d, B, x = setup(n, m)
        self.g = g
        self.d = d
        self.B = B
        self.x = x
        self.m = m
        r = np.linspace(0, a0, 317)
        self.r = r
        self.M = (
            g.mu
            * jv(0, g.mu * np.outer(r, g.r))
            @ (np.sqrt(g.b)[:, None] * (B / d))
            / np.sqrt(2 * np.pi)
        )
        self.N = np.eye(n)
        self.T = g.T(1)
        self.f = g.r * k * 1e-9 / np.sqrt(2)
        self.weight = a0 * a0 * np.pi / g.weight**2

    def walls(self, x):
        v = self.M @ x
        ph = np.unwrap(np.angle(v), axis=0)
        return self.r[:, None] ** 2 / (2 * L0) + (ph - ph[0]) / k

    def loss(self, y, scale=1.0, detail=False):
        g = self.g
        B = self.B
        if len(y) == self.m:
            x = y / norm(y)
        else:
            x = (y[: self.m] + 1j * y[self.m :]) / norm(y)
        x = np.column_stack([x, x.conj()])
        z = B @ x
        v = abs(z)
        I = v * v
        W = self.weight @ (I * I)
        cb = W @ [0.32, 0.68]
        weq = 1000 * a0 / np.sqrt(cb)
        out = 1e6 * I[g.r > 0.17, 0].sum()
        ppm = 2.0e6 * ((1 - self.d**2) @ abs(x[:, 0]) ** 2)
        h = self.walls(x)
        dp = np.diff(h, axis=0) / (self.r[1] - self.r[0])
        dd = np.diff(dp, axis=0) / (self.r[1] - self.r[0])
        pv = 1e6 * np.ptp(h - self.r[:, None] ** 2 / L0, axis=0)
        edge = max(pv)
        curv = abs(dd).max()
        slope = abs(dp).max()
        sel = (abs(dp) / 0.000213 - 1).clip(0)
        cur = (abs(dd) / 0.018 - 1).clip(0)
        fig = 4 * np.sum(sel**2) + 2 * np.sum(cur**2) + 2 * max(edge / 2.8 - 1, 0) ** 2
        r = z.conj() / v
        P = -1j * self.T * np.outer(r[:, 1], r[:, 0])
        d1 = self.f * v[:, 0]
        d2 = self.f * v[:, 1]
        rhs = -1j * (
            (1 + rho) * d1[:, None]
            + 2 * rho * (P.T @ d2)[:, None] * np.array([1.0, -1.0])
        )
        A = solve(self.N - rho * P.T @ P, rhs)
        C = P @ A
        D = C - 2j * d2[:, None] * np.array([1.0, -1.0])
        E = P.T @ D
        norm2 = lambda x: (abs(x) ** 2).sum(0)
        tilt = 1e6 * (norm2(A) - norm2(C) + norm2(D) - norm2(E))
        miss = 1e6 * norm2(A + 1j * d1[:, None])
        laser = 2.6667 * (75 + ppm + 1.411 + 0.0141 * out + 9 * (tilt + 0.0141 * miss))
        # Smooth area/launch/tilt tradeoff. No implicit power scaling.
        s = (
            (cb - 2) * 100
            + fig
            + 0.6 * ppm
            + 0.002 * out
            + scale
            * (
                0.0001 * (laser - 215) @ (laser - 215)
                + 0.006 * np.sum(np.maximum(laser - 284, 0) ** 2)
            )
        )
        if detail:
            return dict(
                score=s,
                wi=1000 * a0 / W[0] ** 0.5,
                we=1000 * a0 / W[1] ** 0.5,
                eff=weq,
                out=out,
                ppm=ppm,
                slope=slope,
                curv=curv,
                pv=edge,
                miss1=miss[1],
                tilt1=tilt[1],
                req=max(laser),
                fig=fig,
            )
        return s


def coeff(Y):
    a = (Y[:19] + 1j * Y[19:]) / norm(Y)
    return np.column_stack((a, a.conj()))


def get(n):

    return np.load(D / (n + ".npz"))["Y"]


def export(n, X):
    q = Search()
    x = coeff(X)
    r = np.linspace(0, a0, 4097)
    B = (
        q.g.mu
        * jv(0, q.g.mu * np.outer(r, q.g.r))
        @ (np.sqrt(q.g.b)[:, None] * (q.B / q.d))
        / np.sqrt(2 * np.pi)
    )
    z = B @ x
    ph = np.unwrap(np.angle(z), axis=0)
    h = r[:, None] ** 2 / (2 * L0) + (ph - ph[0]) / k
    np.savez(D / (n + ".npz"), Y=X, r=r, h=h[:, 0], hE=h[:, 1], v=abs(z[:, 0]), ell=0)


class Stress:
    def __init__(self, files, cut=0.41, pts=4):
        g = self.g = split_grid(124)
        a = Search()
        self.a = a
        self.B = (
            g.mu
            * jv(0, g.mu * np.outer(g.r, a.g.r))
            @ (np.sqrt(a.g.b)[:, None] * (a.B / a.d))
            * np.sqrt(g.b)[:, None]
        )
        d = np.load(D / "physical/selected.npz")
        ff = d["f"]
        m = d["m"]
        groups = {}
        for n in files:
            for row in load("physical/" + n + "_coincide.csv"):
                if float(row["upper"]) < cut:
                    break
                ids = tuple(
                    np.searchsorted(d["ids"], list(map(int, row["ids"].split())))
                )
                groups.setdefault(ids, set()).add(round(float(row["hz"]), 2))
        self.chunks = []
        self.keys = []
        for j in sorted({m[v[0]] for v in groups}):
            ev, U = eigh(g.T(j), check_finite=False)
            keep = abs(ev) > 2e-7
            B = U[:, keep] * np.sqrt(
                ev[keep] * (-1j) ** int(j) * (0.986 * (1 - 75e-6)) ** 0.25
            )
            ids = np.unique([i for v in groups if m[v[0]] == j for i in v])
            front = CubicSpline(
                (1 + roots_legendre(192)[0]) * g.a / 2, d["front"][ids], axis=1
            )(g.r)
            sub = []
            for size in sorted({len(v) for v in groups if m[v[0]] == j}):
                cuts = [v for v in groups if m[v[0]] == j and len(v) == size]
                self.keys.extend(cuts)
                fs = []
                for v in cuts:
                    lo = max(ff[list(v)]) * 0.995
                    hi = min(ff[list(v)]) * 1.005
                    locs = sorted(groups[v])
                    fs.append(
                        [
                            lo,
                            hi,
                            (lo + hi) / 2,
                            *[locs[int(k)] for k in np.linspace(0, len(locs) - 1, pts)],
                        ]
                    )
                fs = np.array(fs)
                scale = (
                    8
                    * np.pi
                    * 1e13
                    / (105 * (2 * np.pi * fs) ** 2 * 299792458 * 1064e-9)
                )
                z = np.exp(1j * np.pi * fs / g.fsr)
                sub.append(
                    (
                        np.searchsorted(ids, cuts),
                        np.stack((z.conj(), z), axis=-1),
                        scale,
                    )
                )
            self.chunks.append((B, front / (np.sqrt(2) if j else 1), sub))

    def calc(self, X):
        v = self.B @ coeff(X)
        phase = (v.conj() / abs(v)) ** 2
        vals = []
        for B, front, sub in self.chunks:
            I = B.T @ (phase[:, 0, None] * B)
            E = B.T @ (phase[:, 1, None] * B)
            lam, T = eig(E @ I, check_finite=False)
            keep = abs(lam) > 1e-11
            l = np.sqrt(lam[keep])
            T = T[:, keep]
            S = (I @ T) / l
            A = front @ (v[:, 0, None].conj() * (B @ T))
            C = front @ (v[:, 1, None].conj() * (B @ S))
            N = l * (T * S).sum(0)
            for ids, Z, scale in sub:
                F = A[ids]
                G = C[ids]
                q = Z[:, :, :, None] * l
                x = q / (1 - q * q)
                y = q * x
                sm = (y[:, :, 0] - y[:, :, 1]) / N
                cross = (x[:, :, 0] - x[:, :, 1]) / N

                def calc(w, u, p):
                    return np.einsum("nik,njk,ntk->ntij", w, u, p).real

                i = calc(F, F, sm)
                e = calc(G, G, sm)
                m = calc(F, G, cross)
                z = np.concatenate(
                    [
                        np.concatenate([i, m], axis=-1),
                        np.concatenate([m.swapaxes(-2, -1), e], axis=-1),
                    ],
                    axis=-2,
                )
                vals.extend((scale * np.linalg.eigvalsh(z)[..., -1]).max(1))
        return np.array(vals)


def run(n, source, weight, alignment, files, loops=2, threshold=0.41):
    s = Stress(files, threshold)
    q = s.a
    X = get(source)
    test = s.calc(X)
    print(n, len(test), max(test), s.keys[np.argmax(test)], flush=True)
    calls = 0
    best = 1e12
    xb = X.copy()
    t0 = time.monotonic()

    def score(x):
        nonlocal calls, best, xb
        calls += 1
        d = q.loss(x, 1.0, True)
        val = (
            d["score"]
            + d["fig"] * 38
            + max(0, d["out"] - 180) ** 2 * 0.00038
            + max(0, d["req"] - 265) ** 2 * 0.009
        )
        val += alignment * (d["miss1"] * 0.10 + max(0, d["req"] - 268) * 0.55)
        if val > best + 100:
            return val + 180
        r = s.calc(x)
        val += weight * (
            np.sum(np.maximum(0, r - 0.675) ** 2) + 2 * max(0, r.max() - 0.755) ** 2
        )
        if val < best:
            best = val
            xb = x.copy()
        return val

    steps = np.tile(np.r_[np.full(14, 0.004), 0.004, 0.002, 0.002, 0.0007, 0.00035], 2)
    rng = np.random.default_rng(420 + int(n[1:]))
    score(X)
    for j in range(270):
        score(
            xb
            + steps
            * rng.normal(size=len(X))
            * (rng.random(len(X)) < 0.28)
            * 0.18 ** (j / 270)
        )
    for j in range(loops):
        x0 = xb.copy()
        minimize(
            lambda z: score(x0 + z * steps),
            np.zeros(len(X)),
            method="L-BFGS-B",
            options=dict(maxiter=22, ftol=1e-9, eps=2e-6, maxls=9),
        )
        r = s.calc(xb)
        row = dict(
            name=n,
            src=source,
            pen=weight,
            steer=alignment,
            calls=calls,
            price=best,
            peak=max(r),
            **q.loss(xb, 1.0, True),
        )
        print(
            n,
            j,
            *(round(float(v), 4) for v in list(row.values())[4:]),
            round(time.monotonic() - t0, 1),
            flush=True,
        )
        export("candidate", xb)
        save("candidate_log.csv", [row])


if __name__ == "__main__":
    run("C5", "C3", 2100.0, 2.5, ["C2", "C3", "T4", "T5", "T6", "A1"])
