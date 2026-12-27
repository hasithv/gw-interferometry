"""Unequal mirrors. The end optic requires its own propagation matrix and intensity fit."""

from spatial import *
import fields as t
import budget as b
import finite
from budget import combine, WI, WE

D = data


def thermal(g, I, nr=40, nz=22, mmax=0):
    return tuple(
        finite.evaluate(g.r, p, nr=nr, nz=nz, wref=w, mmax=mmax)
        for w, p in zip((WI, WE), I)
    )


def build(name, g):
    with np.load(data / (name + ".npz")) as f:
        return f["r"], np.c_[f["h"], f["hE"]], f["v"]


def axis(name, g, N, M):
    r, h, v = build(name, g)
    s = CubicSpline(r, h)
    slope = abs(s(r, 1)).max()
    curv = abs(s(r, 2)).max()
    pv = np.ptp(h - r[:, None] ** 2 / L0, axis=0).max()
    hi, he = s(g.r).T
    b0 = CubicSpline(r, v)(g.r) * g.weight
    b0 /= norm(b0)
    P = g.P() * np.exp(-1j * k * (he[:, None] + hi))
    ev, B = la.eig(P.T @ P, check_finite=False)
    j = abs(b0 @ B).argmax()
    z = ev[j]
    u = B[:, j]
    u *= np.exp(-1j * np.angle(b0 @ u))
    q = P @ u
    q *= np.exp(-1j * np.angle(q @ q) * 0.5) / norm(q)
    a = t.Axis(g, name, hi, b0, 0, N, M)
    a.u = u
    a.q = q
    a.delta = he - hi - (he - hi) @ abs(u) ** 2
    a.e = np.sqrt(z) * np.exp(1j * k * ((he - hi) @ abs(u) ** 2))
    a.r = r
    a.H = h
    I = abs(np.stack([u, q]) / g.weight) ** 2
    F = combine(*thermal(g, I, 48, 25))
    p = max(0, 1e6 * (1 - abs(z) ** 2))
    R0 = b.evaluate(
        **F, loss_ppm=p, power=1.0e6, srm=0.4000, fc=(35.86, 36.36), spectra=True
    )
    a.summary = dict(
        name=name,
        ppm=p,
        wI=1000 / g.thin(u),
        wE=1000 / g.thin(q),
        cb=F["cb"],
        slope=slope,
        curv=curv,
        pv=pv * 1e6,
        tail=1e6 * norm(u[g.r > 0.17]) ** 2,
        ideal=b.ranges(R0["psd"], 768)["bns"],
    )
    original = a.zernike

    def fit(H, n, weighted):
        try:
            a.u = u
            i = original(H, n, weighted)[0]
            a.u = q
            e = original(H, n, weighted)[1]
        finally:
            a.u = u
        return np.stack([i, e])

    a.zernike = fit
    return a


class Asym(t.Driven):
    def __init__(self, a, src, loss):
        super().__init__(a, src, loss)
        self.blocks = []
        for ix, B, D0, W in a.bloc:
            Be = B * np.exp(-1j * k * a.delta)[None, :, None]
            # B is the ITM radial factor. Replace the central Gram matrix by ETM's one.
            F = D0[:, :, None] * self.d.q * (Be.transpose(0, 2, 1) @ Be)
            FI = D0[:, :, None] * self.d.q * (B.transpose(0, 2, 1) @ B)
            self.blocks.append((ix, B, F @ FI, F * (D0 * self.d.q)[:, None, :]))

    def resolvent(self, z):
        rho = self.d.R * z * self.alpha
        pre = []
        for ix, B, F2, FD in self.blocks:
            G = np.linalg.solve(np.eye(F2.shape[1]) - rho * F2, rho * FD)
            pre.append((ix, B, G))

        def green(x):
            y = x.copy()
            for ix, B, G in pre:
                tmp = np.einsum("mnr,mn->mr", B, x[ix])
                y[ix] += np.einsum("mnr,mr->mn", B, np.einsum("mij,mj->mi", G, tmp))
            return y

        y = green(self.v)
        for i in range(16):
            dy = self.v - y + t.r * z * self.B(y)
            if norm(dy) < 1e-11:
                break
            y += green(dy)
        if norm(dy) > 1.0e-10:

            def op(q):
                x = q.reshape(y.shape)
                return green(x - t.r * z * self.B(x)).ravel()

            h, rc = t.gmres(
                t.LinearOperator((y.size, y.size), matvec=op, dtype=complex),
                green(self.v).ravel(),
                rtol=1.0e-12,
                restart=18,
                maxiter=6,
            )
            y = h.reshape(y.shape)
            dy = self.v - y + t.r * z * self.B(y)
        self.errors.append(norm(dy))
        assert norm(dy) < 1.0e-9, norm(dy)
        return y

    def arm(self, H, src=None, fields=True, lens=0.0):
        H = H.copy()
        H[1] += self.a.delta
        return super().arm(H, src, fields, lens)
