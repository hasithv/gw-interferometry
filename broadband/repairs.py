from spring import *


def settings():
    a = coating(0.15)
    b = fix(ref, R6=0.15)
    target = features(ref)
    solved = {
        name: refine(tune(name, pairs[name]), pairs[name])
        for name in ("pole", "m2", "splitters", "bs2", "m8")
    }

    def deck(k):
        return (
            solved[k.removesuffix("_exact")]
            if k != "stiffness"
            else tune("stiffness", pairs[k])
        )

    for key in ["m2", "splitters", "bs2", "m8"]:
        yield key, solved[key]

    def borrow(c, keys):
        return s.mod(c, {(k, i): val(b, k, i) for k, i in keys})

    one = borrow(a, [("M6", 4)])

    def tuneT(t):
        return s.mod(one, {("BS1", 2): t})

    w = tuneT(
        brentq(
            lambda t: features(tuneT(t))["W"].real - target["W"].real,
            0.01,
            0.2,
            xtol=1e-15,
        )
    )
    assert abs(features(w)["W"] - target["W"]) < 1e-8
    yield "base", ref
    yield "bare", a
    yield "pole", deck("pole_exact")
    yield "K30", deck("stiffness")
    yield "W", w

    # Rephase external paths using the actual carrier for each design.
    def match(c, ret=True, axes=True):
        z = features(c)
        da = np.rad2deg(z["nu"] - target["nu"])
        o = da + np.rad2deg(z["alpha"] - target["alpha"])
        d = s.shift(
            c,
            BS2=np.sqrt(2) * da if ret else 0,
            M8=o / 2 if axes else 0,
            M7=-o / 2 if axes else 0,
            M9=-o / 2 if axes else 0,
        )
        return s.mod(
            d,
            {(k, 2): val(d, k) * target["J"] / features(d)["J"] for k in ["L1", "L2"]},
        )

    yield "W_J", match(w, False, False)
    yield "W_J_return", match(w, True, False)
    yield "W_J_axes", match(w, False, True)
    yield "W_J_phases", match(w)
    yield "W_phases", s.mod(match(w), {(k, 2): val(w, k) for k in ["L1", "L2"]})
    yield "pole_J_phases", match(deck("pole_exact"))
    c = borrow(a, [("BS1", 2), ("M2", 2), ("M6", 4)])
    yield "W_mix_J", match(c, False, False)
    yield "W_mix_J_return", match(c, True, False)
    yield "W_mix_J_axes", match(c, False, True)
    yield "joint", b
    # Compare identical auxiliary settings with only the M6 phase off, or BS1 off.
    for name, k, i in [("offPhase", "M6", 4), ("offBS1", "BS1", 2)]:
        yield name, s.mod(b, {(k, i): val(a, k, i)})
    # Same two local knobs after fixing all auxiliary optics to their joint values.
    # Solve for the reference full delayed pole instead of W.
    yield "pole_with_aux", refine(b, pairs["pole"])
