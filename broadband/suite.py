"""Independent, approximate descriptor check and exact-delay refinement."""

from closed import *


def settings(name):
    g = initial(name)
    if name == "B":
        g = replace(g, fa=0.75, am=0.11, ca=3.0)
    if name == "Voyager":
        g = replace(g, tilt=45e-6)
    return replace(
        g,
        b=40 if name == "Voyager" else 20,
        plateau=g.b,
        zero=0.1 if name == "Voyager" else 2.5,
    )


def rat(g, z, fp):
    return (
        (g.b**2 + 1.35 * g.b * z)
        * (1 + z / fp)
        / (1 + z / (9 * g.b)) ** 2
        * ((z + g.zero) / (z + g.zero * g.b / g.plateau)) ** 2
    )


def poles(L):
    # Independent of the Schur reduction and the frequency sweep. Optical propagation delays
    # use [1/1] Pade, each local and electronic filter gets a companion realization.
    p = L.p
    n = L.n
    m = L.m
    N = n + m
    g = L.g
    A = p.M0 + p.M1
    E = (p.M0 - p.M1) * (np.pi * p.dely)
    A[n:, n:] += L.D / 400
    E[n:, n:] += np.diag(L.visc / 400)
    bank = []

    def add(left, right, b, d, tau, scale):
        if tau:
            b = np.polymul(b, [-np.pi * tau, 1.0])
            d = np.polymul(d, [np.pi * tau, 1.0])
        # Normalizing the polynomial variable improves the companion conditioning.
        b = np.pad(b, (len(d) - len(b), 0))
        v = scale ** np.arange(len(d) - 1, -1, -1, dtype=float)
        b = b * v
        d = d * v
        b = b / d[0]
        d = d / d[0]
        A[n:] += left @ right * b[0] / 400
        bank.append((left / 400, right, b[1:] - b[0] * d[1:], d[1:], scale))

    for r, b, d in L.ctrl:
        mask = np.flatnonzero(np.diag(r))
        I = np.eye(m)[mask]
        add(r[:, mask], np.pad(I, ((0, 0), (n, 0))), b, d, L.sp.delay, 4.0)
    T = np.array([[1.0, g.mismatch], [g.mismatch, 1.0]])
    V = L.cmd @ T
    if g.cg:
        b = np.polymul([1.35 * g.b, g.b**2], [1 / L.fp, 1.0])
        d = np.poly([-9 * g.b] * 2) / (9 * g.b) ** 2
        if g.plateau:
            b = np.polymul(b, np.poly([-g.zero] * 2))
            d = np.polymul(d, np.poly([-g.zero * g.b / g.plateau] * 2))
        add(
            ((V[:, 0] + g.tilt * V[:, 1]) * g.cg)[:, None],
            np.pad(L.obs[None, :], ((0, 0), (0, m))) * 1.0e-9,
            b * 1.0e9,
            d,
            g.delay,
            15.0,
        )
    if g.diff * g.dg:
        assert g.band_order == 1
        add(
            (V[:, 1] * g.diff * g.dg * 1e-5)[:, None],
            np.pad(L.sumrow[None, :], ((0, 0), (0, m))) * 1e-5,
            np.array([2 * g.width, 0.0]) * 1.0e5,
            [1.0, 2 * g.width, g.center**2],
            g.delay + 1 / C,
            20.0,
        )
    size = N + m + sum(len(d) * len(R) for _, R, _, d, _ in bank)
    a = np.zeros((size, size), complex)
    e = a.copy()
    a[:N, :N] = A
    e[:N, :N] = E
    a[N : N + m, N : N + m] = -np.eye(m)
    e[N : N + m, n:N] = np.eye(m)
    e[n:N, N : N + m] = np.eye(m) / 400
    j = N + m
    for U, R, b, d, scale in bank:
        k = len(R)
        # balance the input/output factors of this block
        w = np.sqrt(la.norm(U) * la.norm(b) / la.norm(R))
        R = R * w
        U = U / w
        a[j : j + k, :N] = -R
        for i, di in enumerate(d):
            h = j + i * k
            e[h : h + k, h : h + k] = np.eye(k) / scale
            a[n:N, h : h + k] = U * b[i]
            a[j : j + k, h : h + k] = di * np.eye(k)
            if i:
                a[h : h + k, h - k : h] = -np.eye(k)
        j += len(d) * k
    eig = la.eigvals(-a, e, check_finite=False)
    return eig[np.isfinite(eig)]


def refine(L, z):
    # Newton correction from left and right singular vectors of exact, delayed dynamic stiffness.
    def A(z):
        diag, D, R = L.reduced(z)
        return D + L.cmd @ L.gains(z) @ R

    for i in range(15):
        eps = 1e-5
        M = A(z)
        u, s, v = la.svd(M)
        J = (A(z + eps) - A(z - eps)) / (2 * eps)
        dz = s[-1] / (u[:, -1].conj() @ J @ v[-1].conj())
        z -= dz
        if abs(dz) < 2e-9:
            break
    return z, la.svdvals(A(z))[-1], abs(dz)


def common_settings(name):
    return replace(
        settings(name),
        fa=0.95,
        am=0.07,
        ca=4.0,
        fx=4.5,
        ax=0.12,
        cx=16.0,
        plateau=350.0,
        b=20.0,
        zero=2.5,
    )


import closed
from mode import numbers
from unittest.mock import patch

F = np.geomspace(30.0, 5000.0, 301)


def original(k):
    return optics(k)


def instance(k, i=0):
    return Locked(k, common_settings(k), offsets[i])


def align(a):
    if not any(l[1] == "direct" for l in a):
        return a
    h = val(a, ("M2", 4))
    b = shift(
        a, BS1=np.sqrt(2) * h, M5=h, M2=-h, M4=-h, M1=h, M3=h, L3=2 * h, SQZ1=2 * h
    )
    return [l for l in b if l[1] != "direct"] + [
        [
            "bs1",
            "phaseRelay",
            "0",
            "0",
            str(h * np.sqrt(2)),
            "45",
            "in2",
            "out2",
            "u2",
            "u3",
        ],
        ["s", "forward", "1", "c", "in2"],
        ["s", "up", "1", "out2", "g"],
    ]
