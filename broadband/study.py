import csv, hashlib
import numpy as np
from scipy.optimize import brentq
import suite as s, mode, sim

ref = s.inp("two-pump")


def val(a, n, i=2):
    return s.val(a, (n, i))


def width(t, o, L=4000.0, eps=0.999995):
    ri, ro = np.sqrt(eps - t), np.sqrt(eps - o)
    a = (ri - eps * ro) / (ri + eps * ro)
    b = (1 - ri * ro) / (1 + ri * ro)
    return (b - a) * s.C / (4 * np.pi * L)


def features(a):
    p = s.Net(a)
    T = val(a, "BS1")
    R = 0.999995 - T
    mu = 1 / sum(1 / p.mu[:4])
    w = mu / p.mu[:4]
    gs = []
    g = 0.0
    for i in (1, 3):
        t = val(a, "M" + str(i + 1))
        gs.append(width(t, val(a, "M" + str(i))))
        U = p.inc[p.ns["m" + str(i + 1) + "b"]]
        g += (
            np.sqrt(t / T)
            * abs(U)
            * (1 if i == 1 else np.sqrt(R))
            * (w[i - 1] + w[i] * (1 - t / 4))
            / (1 + np.sqrt(0.999995 - t))
        )
        if i == 1:
            alpha = np.angle(U)
    g *= 2 / (2 * np.pi * 4000)
    gamma = (gs[0] + R * gs[1]) / T
    r = s.amp(a, "M6")
    return dict(
        W=gamma * (1 - r) / (1 + r),
        gamma=gamma,
        J=s.K * s.C * g * g / gamma,
        alpha=alpha,
        nu=np.angle(1 + r),
        b=R * gs[1] / gs[0],
        mu=mu,
    )


def fix(a, R6=None, angle=None):
    x = features(a)
    W = x["W"]
    k = W.imag / W.real
    if angle is not None:
        phi = np.deg2rad(angle - 90)
        u = np.sin(2 * phi)
        h = k / (u + np.hypot(k, u))
    else:
        h = np.sqrt(R6)
        phi = np.arcsin(k * (1 - h * h) / (2 * h)) / 2
    assert np.isfinite(phi) and 0 < h * h < 0.999995
    gam = W.real * abs(1 - h * np.exp(2j * phi)) ** 2 / (1 - h * h)
    T0 = val(a, "BS1")
    eps = 1 - val(a, "BS1", 3)
    T = eps * T0 * x["gamma"] / (T0 * x["gamma"] + (eps - T0) * gam)
    gx = gam * T / (1 + x["b"])
    t = brentq(lambda z: width(z, val(a, "M1")) - gx, 1.0e-10, 0.08, xtol=1.0e-15)
    b = s.mod(
        a,
        {
            ("BS1", 2): T,
            ("M2", 2): t,
            ("M6", 2): 0.999995 - h * h,
            ("M6", 4): 90 + np.rad2deg(phi),
        },
    )
    da = np.rad2deg(features(b)["nu"] - x["nu"])
    b = s.shift(b, BS2=np.sqrt(2) * da)
    o = da + np.rad2deg(features(b)["alpha"] - x["alpha"])
    c = s.shift(b, M8=o / 2, M7=-o / 2, M9=-o / 2)
    power = x["J"] / features(c)["J"]
    ans = s.mod(c, {(k, 2): power * val(c, k) for k in ("L1", "L2")})
    assert abs(features(ans)["W"] / W - 1) < 1e-8
    return ans


def designs():
    yield "B", "base", "B", ref
    # Logarithmic ends and near-uniform center. Include past controls explicitly.
    rs = np.r_[
        0.000685,
        0.00074,
        0.00095,
        0.001,
        0.0016,
        0.0023,
        0.0038,
        0.0059,
        0.0097,
        0.012,
        0.017,
        0.023,
        0.03,
        0.04,
        0.05,
        0.06,
        0.07,
        0.08,
        0.09,
        np.arange(10, 91, 2) / 100,
        0.156,
        0.317,
        0.93,
        0.94,
        0.95,
        0.96,
        0.97,
        0.98,
        0.985,
        0.99,
        0.995,
        0.999,
    ]
    for j, r in enumerate(rs):
        name = "r" + str(int(round(r * 1e6))).zfill(6)
        yield name, "R", "B", fix(ref, R6=r)
        yield name + "x", "R-raw", "B", s.mod(ref, {("M6", 2): 0.999995 - r})
    for j, a in enumerate(
        [
            90.05,
            90.1,
            90.2,
            90.5,
            91.0,
            91.5,
            92.0,
            92.5,
            93.0,
            94.0,
            95.0,
            97.0,
            100.0,
            105.0,
            110.0,
            115.0,
            120.0,
            125.0,
            130.0,
            135.0,
            145.0,
            155.0,
            165.0,
            175.0,
            179.0,
        ]
    ):
        yield "p%02d" % j, "angle", "B", fix(ref, angle=a)
        yield "p%02dx" % j, "angle-raw", "B", s.mod(ref, {("M6", 4): a})
    for j, kw in enumerate(
        [
            dict(M8=0.0031, BS2=-0.92),
            dict(M8=-0.006, BS4=0.7),
            dict(M7=0.0049, BS2=1.36, L3=-0.9),
            dict(M9=1.12, BS4=-1.25),
            dict(BS2=-5.0, M6=-1.35, SQZ1=3.6),
            dict(M6=2.7, L3=1.26),
            dict(M8=0.018, L3=-6.5),
            dict(BS4=3.1, M6=-3.5, SQZ1=-1.5),
        ]
    ):
        n = "t%d" % j
        a = s.shift(ref, **kw)
        yield n, "tuned", n, a
        for k, r in enumerate([0.027, 0.126, 0.288, 0.544, 0.827]):
            yield n + "r" + str(k), "retuned", n, fix(a, R6=r)
    a = fix(ref, R6=0.317)
    for m in ["M2", "BS1", "BS2", "M6", "M8", "M7", "M9"]:
        i = 2 if m in ("M2", "BS1") else 4
        yield "omit" + m, "omit", "B", s.mod(a, {(m, i): val(ref, m, i)})


from numpy.polynomial import Polynomial as Poly


def predict(a):
    x = features(a)
    W = x["W"]
    r7, r8, r9, link, S = [s.amp(a, k) for k in ["M7", "M8", "M9", "BS4", "BS2"]]
    A = 1 - r9.conjugate() * link**2 * r7
    B = r8.conjugate() * (
        r7.conjugate() - (1 - val(a, "M7", 3)) * link**2 * r9.conjugate()
    )
    d = 2 * np.pi * val(a, "filter") / s.C * (A + B)
    beta = (A - B) / d
    eta = -1j * S * link * np.sqrt(val(a, "M7") * val(a, "M8") * val(a, "M9")) / d
    L = eta * np.exp(-2j * x["nu"])
    z = Poly([0.0, 1.0])
    ri, ro = abs(s.amp(a, "M4")), abs(s.amp(a, "M3"))
    eps = 1 - val(a, "M4", 3)
    delta = (
        ((1 - ri * ro) / (1 + ri * ro) + (ri - eps * ro) / (ri + eps * ro))
        * s.C
        / (4 * np.pi * 4000)
    )
    q = z + delta
    P = (z + beta) * (q + W) - L * (q - W.conjugate())
    n = z + beta - L
    cc = lambda p: Poly(p.coef.conjugate())
    K = 0.5j * x["J"] * (n * cc(P) - cc(n) * P)
    roots = (x["mu"] * (2 * np.pi * z) ** 2 * P * cc(P) + K).roots()

    def spring(freq):
        return K(freq * 1j) / P(freq * 1j) / cc(P)(freq * 1j)

    return spring, roots


def clamped(p, f):
    N = 2 * p.n
    r = mode.splu(p.matrix(2j * np.pi * f)[:N, :N]).solve(p.R[:N], "T") * np.exp(
        -2j * np.pi * f / s.C
    )
    return s.numbers(p, p.detection(f, np.r_[r, np.zeros(len(p.mu))], True))
