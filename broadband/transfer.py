"""Test the change of effective reflector on the original Type 5 file."""

import suite as s
import numpy as np
from math import pi
import csv, sim, argparse

ref = s.inp("sol00")
inner, outer, iy, oy = s.arms
bs = "B2_3"
left, right = "MB2_3_r", "MB3_3_l"
pump = "L_1_0"


def T(a, k):
    return s.val(a, (k, 2))


def rate(a, i, o, L):
    t = 2 * np.pi * L / s.C
    ri, ro = [abs(s.amp(a, j)) for j in [i, o]]
    u = (1 - s.val(a, (i, 3))) * ro
    return ((1 - ri * ro) / (1 + ri * ro) - (ri - u) / (ri + u)) / (2 * t)


def features(a):
    p = s.Net(a)
    u, v = [abs(s.amp(a, j)) for j in (left, right)] if left in p.idx else (0.0, 0.0)
    r = (u - v) / (1 - u * v)
    t = T(a, bs)
    R = 1 - t - s.val(a, (bs, 3))
    X, Y = s.powers(p)["PX"], s.powers(p)["PY"]
    g1, g2 = rate(a, inner, outer, T(a, "mRL_1_3")), rate(a, iy, oy, T(a, "mUD_2_2"))
    gamma = (g1 + R * g2) / t
    w = gamma * (1 - r) / (1 + r)
    b = R * g2 / g1
    mu = 1 / sum(1 / p.masses[j] for j in s.arms)
    overlap = 0
    for i, o, proj, L in [
        (inner, outer, 1.0, T(a, "mRL_1_3")),
        (iy, oy, np.sqrt(R), T(a, "mUD_2_2")),
    ]:
        weight = mu * (1 / p.masses[o] + (1 - T(a, i) / 4) / p.masses[i])
        overlap += (
            proj
            * np.sqrt(T(a, i) / t)
            / (1 + abs(s.amp(a, i)))
            * abs(p.b[p.idx[o][1]])
            * weight
            / L
        )
    return dict(
        t=t,
        r=r,
        W=w,
        b=b,
        gamma=gamma,
        J=overlap**2 / gamma,
        PX=X,
        PY=Y,
        pump=T(a, pump),
    )


def design(t=None):
    from scipy.optimize import brentq

    a = ref
    h = features(a)
    eps = 1 - s.val(a, (bs, 3))
    if t is None:
        t = eps * h["t"] * h["gamma"] / (h["t"] * h["gamma"] + (eps - h["t"]) * h["W"])
    bare = s.mod(a, {(bs, 2): t})
    g = h["gamma"] * h["t"] / t * (eps - t) / (eps - h["t"])
    r = (g - h["W"]) / (g + h["W"])
    u = 0.0 if abs(r) < 1e-12 else abs(s.amp(a, left))
    v = (u - r) / (1 - u * r)
    assert 0 <= v + 1e-12 < 1
    corner = s.mod(
        bare, {(j, 2): 1 - s.val(a, (j, 3)) - y * y for j, y in [(left, u), (right, v)]}
    )
    gx = g * t / (1 + h["b"])
    x = brentq(
        lambda k: rate(s.mod(a, {(inner, 2): k}), inner, outer, T(a, "mRL_1_3")) - gx,
        1e-8,
        0.04,
        xtol=1e-15,
    )
    pair = s.mod(corner, {(inner, 2): x})
    return (
        bare,
        corner,
        pair,
        s.mod(pair, {(pump, 2): h["pump"] * h["J"] / features(pair)["J"]}),
    )


def removed(compensate):
    a = design()[-1]
    a = [r for r in a if r[1] not in [left, right, "SL" + left, "SL" + right]]
    for r in a:
        if r[1] == "mRL_2_3":
            r[2] = str(float(r[2]) + 2)
            r[3:] = ["nB2_3r", "nB3_3l"]
    if compensate:
        a = s.shift(a, finBSref1=180 / np.sqrt(2), L_3_4=180.0)
    return a


def trials():
    d = 180 / np.sqrt(2)
    a = removed(False)
    yield "removeRaw", a
    yield "removeFix", removed(True)
    yield "skip31", s.shift(a, B3_2=d, finBSref2=d)
    yield "cut", s.shift(a, B3_2=d, B3_1=d, finBSref2=d)
    yield (
        "unmatchedCut",
        s.mod(
            s.shift(a, B3_2=d, B3_1=d, finBSref2=d),
            {(k, 2): T(ref, k) for k in (bs, inner, pump)},
        ),
    )


def S(a):
    # Signed real reflections in a lossless short path approximation
    u, v = [s.amp(a, j).real for j in [left, right]]
    r = (u - v) / (1 - u * v)
    ell = T(a, "SLMB2_3_l")
    q = T(a, "mRL_2_3")
    return dict(
        u=u,
        v=v,
        r=r,
        ell=ell,
        L_bs=2 * ell * (1 - r) / (T(a, bs) * (1 + r)),
        L_pair=q * (1 + v) / (1 - v),
    )


def phase(a):
    z = S(a)
    h = S(ref)
    return -2 * pi * 5000.0 / s.C * (z["L_bs"] + z["L_pair"] - h["L_bs"] - h["L_pair"])


def moved(a):
    # Put the reflector next to the BS using a 90 degree deck rotation. Keep the far mirror transparent.
    v = S(a)["r"]
    return s.mod(
        a,
        {
            (left, 2): 1 - s.val(a, (left, 3)) - v * v,
            (left, 4): 90.0,
            (right, 2): 1 - s.val(a, (right, 3)),
        },
    )


def shorten(a):
    # Separate theoretical test, permits changing the four canonical 1 m stubs.
    b = moved(a)
    h = S(ref)
    z = S(b)
    L = (h["L_bs"] + h["L_pair"] - z["L_pair"]) / z["L_bs"]
    return s.mod(b, {("SLMB2_3_" + j, 2): L for j in "lrud"})


def extension():
    for i in [25, 35, 40, 45, 55, 65]:
        a = design(i / 100)[-1]
        for label, b in [
            ("originalPlacement", a),
            ("near", moved(a)),
            ("trim", shorten(a)),
        ]:
            yield f"{i}_{label}", label, b


def cases():
    yield "original", ref
    for i in [3, 4, 7, 12, 20, 30, 50, 70]:
        for kind, a in zip(["bare", "corner", "pair", "matched"], design(i / 100)):
            if kind != "pair":
                yield f"{i}{kind}", a
    yield from trials()
    for k, _, a in extension():
        yield k, a


def run(kat=False):
    expected = {}
    for key in ["verify", "phasecheck"]:
        with (s.root / "reference" / ("zoo-" + key + ".csv")).open() as f:
            expected.update({r["name"]: r for r in csv.DictReader(f)})
    rows = []
    for name, a in cases():
        p = s.Net(a)
        H, q = np.array([s.numbers(p, p.response(i, True))[:2] for i in s.F]).T
        if kat:
            v = sim.sim(a, n=len(s.F) - 1, lo=30, hi=5000, full=False)
            np.testing.assert_allclose(v["f"], s.F, rtol=1e-8)
            np.testing.assert_allclose(v["H"], H, rtol=1e-5, atol=0)
            np.testing.assert_allclose(v["q"], abs(q), rtol=1e-5, atol=0)
            H, q = v["H"], v["q"]
        Q = np.abs(q / H) * 1e25
        if name == "original":
            Q0 = Q
            H0 = H
        e = max(abs(Q / Q0 - 1))
        h = max(abs(H / H0 - 1))
        r = expected[name]
        np.testing.assert_allclose(
            [Q[0], e, h],
            list(map(float, [r["q30"], r["qerr"], r["herr"]])),
            rtol=0.0001,
            atol=2e-7,
        )
        rows.append(
            dict(
                name=name,
                Q30=Q[0],
                maxQ=e,
                maxH=h,
                phase5k=np.angle(H[-1] / H0[-1]),
                predicted=phase(a) if "_" in name else "",
            )
        )
        if name in ("original", "cut", "45_near", "45_trim"):
            print(rows[-1])
    with (s.out / "transfer.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kat", action="store_true")
    run(parser.parse_args().kat)
