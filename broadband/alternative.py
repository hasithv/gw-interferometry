from spring import *

x0 = features(ref)


def build(r6, phi, t):
    # Restore b using M2, at the candidate BS1 setting.
    gy = width(val(ref, "M4"), val(ref, "M3"))
    gx = (1 - val(ref, "BS1", 3) - t) * gy / x0["b"]
    t2 = brentq(lambda v: width(v, val(ref, "M1")) - gx, 1e-9, 0.05, xtol=1e-15)
    a = s.mod(
        ref, {("M6", 2): 0.999995 - r6, ("M6", 4): phi, ("BS1", 2): t, ("M2", 2): t2}
    )
    da = np.rad2deg(features(a)["nu"] - x0["nu"])
    a = s.shift(a, BS2=np.sqrt(2) * da)
    o = da + np.rad2deg(features(a)["alpha"] - x0["alpha"])
    a = s.shift(a, M8=o / 2, M7=-o / 2, M9=-o / 2)
    a = s.mod(a, {(k, 2): val(a, k) * x0["J"] / features(a)["J"] for k in ("L1", "L2")})
    return a


def exact(a):
    # Use the reduced root only as a seed for the full free-plant root, check residual.
    z, res, _ = mode.exact(s.Net(a), pole(a))
    assert res < 1e-8 and abs(z - pole(a)) < 0.01
    return z


def solve():
    target = exact(ref)
    x = [val(ref, "M6", 4), 100 * val(ref, "BS1")]
    rows = []
    for r6 in np.linspace(0.065695, 0.15, 11)[1:]:

        def err(xx):
            z = exact(build(r6, xx[0], xx[1] / 100)) - target
            return [z.real, z.imag]

        result = root(err, x, tol=1e-10)
        x = result.x
        assert np.linalg.norm(err(x)) < 1e-8
        a = build(r6, x[0], x[1] / 100)
        z = exact(a)
        ftr = features(a)
        assert max(abs(ftr[k] / x0[k] - 1) for k in ["J", "b"]) < 1e-10
        rows.append(
            dict(
                R6=r6,
                phi=x[0],
                T=x[1] / 100,
                ring=z.imag,
                decay=-z.real,
                Wr=ftr["W"].real,
                Wi=ftr["W"].imag,
                b=ftr["b"],
                J=ftr["J"],
            )
        )
    return a
