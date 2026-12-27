import suite as s
from construct import dc
from paths import Paths, c, k
from scipy.optimize import brentq
import numpy as np
from numpy.polynomial import Polynomial as Poly

split = s.inp("split")
two = s.inp("two-pump")
scale = s.val(two, ("L3", 2)) / s.val(split, ("L3", 2))


def as_two(a, r):
    p = s.Net(a)
    b = [row.copy() for row in a if row[1] not in ("inputBS", "linkPump", "Pump")]
    for row in b:
        if row[0] == "attr":
            row[3] = str(r * float(row[3]))
        if row[0] == "l":
            row[2] = str(r * float(row[2]))
    for j in (1, 2):
        n = "nL" + str(j)
        u = p.b[p.ns[n]]
        b.append(
            [
                "l",
                "L" + str(j),
                str(r * abs(u) ** 2),
                "0",
                str(np.angle(u, deg=True)),
                n,
            ]
        )
    return b


def edit(d, **kw):
    r = []
    for l in d:
        l = l[:]
        if l[0] in ("m1", "bs1", "l", "sq"):
            k = l[1]
            if k in kw:
                l[4] = str(float(l[4]) + kw[k])
            if "T" + k in kw:
                l[2] = str(kw["T" + k])
            if "P" + k in kw:
                l[2] = str(kw["P" + k] * float(l[2]))
        r.append(l)
    return r


def take(m, j):
    a = m.a[j if type(j) == str else "M" + str(j)]
    T, L, phi = map(float, a[2:5])
    u = np.sqrt(1 - T - L)
    v = np.exp(2j * np.deg2rad(phi) * (1.0 if a[0] == "m1" else np.sqrt(0.5)))
    return u, T, 1 - L, v, u * v, 1j * np.sqrt(T)


def calc(m):
    tau = 2 * np.pi * 4000 / c
    tf = 2 * np.pi * 3000 / c
    ts = take(m, "BS1")[1]
    rs = take(m, "BS1")[4].real
    vals = []
    for j in [1, 3]:
        ro, to = take(m, j)[0:2]
        ri, ti = take(m, j + 1)[0:2]
        ai = (ri - take(m, j + 1)[2] * ro) / (ri + take(m, j + 1)[2] * ro) / tau
        bi = (1 - ri * ro) / (1 + ri * ro) / tau
        g = (bi - ai) / 2
        g0 = (bi + ai) / 2
        U = m.dc["arms"][j][0][3]
        h = (
            -2
            * np.sqrt(ti)
            / (1 + ri)
            / (2 * tau * np.sqrt(ts))
            * (1 if j == 1 else rs)
        )
        w = abs(m.V[j - 1]) + abs(m.V[j]) * (1 - ti / 4)
        vals.append((g, h, U, w))
    b = (vals[0][0] + rs**2 * vals[1][0]) / ts
    # Approximate both arm loss widths by the Y width. They differ by less than 3e-9 Hz.
    a = b - g0
    b = b + g0
    alpha = np.angle(vals[0][2])
    g = sum(abs(h * U) * w for _, h, U, w in vals) * 2 / c
    r6, T6, e6, v6, r, t = take(m, 6)
    u7, T7, e7, v7, r7, t7 = take(m, 7)
    u8, T8, e8, v8, r8, t8 = take(m, 8)
    u9, T9, e9, v9, r9, t9 = take(m, 9)
    link = take(m, "BS4")[4]
    S = take(m, "BS2")[4]
    q = link**2 * v7 * r9.conjugate()
    d7 = 1 - u7 * q
    d78 = (u7 - e7 * q) / (v7 * v8)
    U = 1 / (v7 * v8)
    z = Poly([0.0, 1.0])
    a1 = 1 + tf * z
    a2 = 1 - tf * z
    df = d7 * a1 - u8 * d78 * a2
    d = df.coef[-1]
    beta = df.coef[0] / d
    J = t9 * link * t7 * t8 / d
    B = S * J
    n8 = v8 * (u8 * d7 * a1 - e8 * d78 * a2) / d
    n9 = (
        r9 * (a1 - u7 * u8 * U * a2) - e9 * link**2 * v7 * (u7 * a1 - e7 * u8 * U * a2)
    ) / d
    rho = r * (z + beta) - e6 * B
    ell = z + beta - r.conjugate() * B
    den = (z + b) * ell - (a - z) * rho
    u = -np.exp(1j * np.deg2rad(float(m.a["SQZ1"][4])))
    rr, tt = take(m, "BS3")[4:]
    aa = m.a["L3"]
    W = (
        rr
        * (tt.conjugate() - tt)
        * np.sqrt(float(aa[2]))
        * np.exp(-1j * np.deg2rad(float(aa[4])))
    )
    cc = lambda p: Poly(p.coef.conjugate())
    L = -g * np.exp(-1j * alpha)
    C = 1j * k * c * g * np.exp(1j * alpha) * W * S * t * n9
    F = L * t * n8 * u
    D = den * cc(den)
    kn = 1j * k * c * g**2 * (rho * cc(ell) - cc(rho) * ell)
    cn = C * cc(den) + cc(C) * den
    fn = F * cc(den) + cc(F) * den
    mn = m.mu * (2 * np.pi) ** 2 * (0.95**2 + z * z) * D + kn
    # The degree-four direct polynomial drops the O((tf*f)^2) propagation
    # remainder. spec() uses the complete rational numerator, not this shortcut.
    dn, rmd = divmod(
        W * u * (J * den + S * n9 * n8 * (r.conjugate() * (b + z) - e6 * (a - z))),
        z + beta,
    )
    dn = dn * cc(den) + cc(dn) * den

    def spec(f):
        x = 1j * f
        di = J / (x + beta) + S * n9(x) * (r.conjugate() * (b + x) - e6 * (a - x)) * n8(
            x
        ) / ((x + beta) * den(x))
        dbar = J / (beta - x) + S * n9(-x) * (
            r.conjugate() * (b - x) - e6 * (a + x)
        ) * n8(-x) / ((beta - x) * den(-x))
        dO = W * u * di + (W * u * dbar).conj()
        M = mn(x) / D(x)
        K = kn(x) / D(x)
        return dict(
            C=cn(x) / D(x),
            K=K,
            F=fn(x) / D(x),
            M=M,
            d=dO,
            J=1 + cn(x) * fn(x) / mn(x) / D(x) / dO,
        )

    return dict(
        a=a,
        b=b,
        g=g,
        alpha=alpha,
        eta=B,
        beta=beta,
        rho=rho,
        ell=ell,
        den=den,
        D=D,
        kn=kn,
        cn=cn,
        fn=fn,
        mn=mn,
        spec=spec,
        dn=dn,
        rmd=rmd,
        c1=C,
        f1=F,
        n8=n8,
        n9=n9,
    )


def arm(m, j):
    ro, to = take(m, j)[:2]
    ri, ti, ei = take(m, j + 1)[:3]
    tau = 2 * np.pi * 4000 / c
    a = (ri - ei * ro) / (ri + ei * ro) / tau
    b = (1 - ri * ro) / (1 + ri * ro) / tau
    return (b - a) / 2, (a + b) / 2


def feature(d):
    m = Paths(d)
    p = calc(m)
    g = (p["a"] + p["b"]) / 2
    de = (p["b"] - p["a"]) / 2
    rr = take(m, 6)[4]
    h = abs(rr)
    U = 1 + rr
    W = g * (1 - rr) / U
    G = W + de
    eta = p["g"] ** 2 / g
    return dict(
        gamma=g,
        delta=de,
        G=G,
        W=W,
        H=eta,
        alpha=p["alpha"],
        v=np.angle(U),
        R=h * h,
        phi=np.angle(-rr) / 2,
        mu=m.mu,
        px=abs(m.dc["arms"][1][0][3]) ** 2,
        py=abs(m.dc["arms"][3][0][3]) ** 2,
    )


def wm(d):
    # Tuned real widths, independent of static rotation
    stub = Paths(split)
    stub.a.update({x[1]: x for x in d if x[0] in ("m1", "bs1", "l")})
    t = take(stub, "BS1")[1]
    gx, dx = arm(stub, 1)
    gy, dy = arm(stub, 3)
    return t, gx, gy, dy


def strip6(a):
    return [r[:] for r in a if r[1] not in ("M6", "r6", "f6")] + [
        ["s", "plain", "2", "east", "a"]
    ]


def solve6(a=split, keep=False):
    p = feature(a)
    m = Paths(a)
    W = p["W"]
    kap = W.imag / W.real
    chi = np.angle(-np.exp(2j * (np.arctan(kap) + p["v"])))
    ratio = p["px"] / p["py"]

    def trial(T, finish=False):
        th = 2 * np.arctan(kap * T / (2 - T))
        q = edit(
            strip6(a), TBS1=T, BS1=np.rad2deg(th) / np.sqrt(2), M5=np.rad2deg(th) / 2
        )
        b = dc(
            q,
            peak=p["py"],
            mass=185.0,
            through=1994.0,
            L=float(m.a["L3"][2]),
            balance=np.sqrt(ratio),
        )
        _, gx, gy, dy = wm(b)
        if not finish:
            return (gx + (1 - T) * gy) * (1 + np.tan(th / 2) ** 2) / (
                1 + kap**2
            ) / T - W.real
        h = np.rad2deg(th - chi) / 2
        b = edit(b, BS1=-np.sqrt(2) * h, M5=-h, M2=h, M4=h, M1=-h, M3=-h)
        P = s.Net(b)
        gxsum = gx + (1 - T) * gy
        X = P.inc[P.ns["m2b"]]
        Y = P.inc[P.ns["m4b"]]
        rot = np.arctan(kap) - th / 2 - np.angle(X) - np.pi / 2 + p["v"] + p["alpha"]
        wx = 1 / (1 + ratio)
        if keep:
            wx = m.mu * sum(1 / m.mass[:2])
        t2 = s.val(b, ("M2", 2))
        t4 = s.val(b, ("M4", 2))
        tau = 2 * np.pi * 4000 / s.C
        H = (
            4
            / s.C**2
            / tau
            * (
                np.sqrt(gx) * abs(X) * wx * (1 - t2 / 8)
                + np.sqrt((1 - T) * gy) * abs(Y) * (1 - wx) * (1 - t4 / 8)
            )
            ** 2
            / gxsum
        )
        mu = m.mu * H / p["H"]
        masses = m.mass if keep else [2 * mu / wx] * 2 + [2 * mu / (1 - wx)] * 2
        b = s.mod(
            b, {("mass", "M" + str(i + 1)): mass for i, mass in enumerate(masses)}
        )
        phase = -np.rad2deg(rot) - 2 * h
        return (
            edit(b, SQZ1=phase, L3=phase),
            b,
            dict(
                gain=np.sqrt(H / p["H"]),
                phase=phase,
                phi=2 * h,
                theta=np.rad2deg(th),
                chi=np.rad2deg(chi),
                kap=kap,
                nu=np.rad2deg(p["v"]),
                T=T,
                W=W,
            ),
        )

    return trial(brentq(trial, 0.009, 0.083, xtol=1.0e-14), True)


def axes(a):
    p = s.Net(a)
    return np.array([p.inc[p.ns[k]] for k in ["m4b", "readout", "m2b"]])


def dcfix(a):
    y = axes(a)[0]
    dx = np.deg2rad(s.val(a, ("L3", 4)) - s.val(two, ("L3", 4)))
    b = axes(two)[1] * np.exp(1j * dx)
    # Unit source fields at each pump. Keep Y fixed, restore complex DC signal relative to L3.
    d = dict()
    for k in ["L1", "L2"]:
        d[k, 4] = 0
        d[k, 2] = 0
    A = np.array([axes(s.mod(a, {**d, (j, 2): 1.0}))[:2] for j in ("L1", "L2")]).T
    e = np.linalg.solve(A, [y, b])
    return s.mod(
        a,
        {
            (j, k): v
            for j, j0 in zip(("L1", "L2"), e)
            for k, v in [(2, abs(j0) ** 2), (4, np.angle(j0, deg=True))]
        },
    )


def removal():
    keep, blind, _ = solve6(keep=True)
    restored = as_two(keep, scale)
    return dict(
        drop=as_two(strip6(split), scale),
        noaxes=as_two(blind, scale),
        dark=restored,
        dc=dcfix(restored),
    )
