from study import *
from two_pump_paths import Paths
from scipy.optimize import root


def pole(a):
    return min(predict(a)[1], key=lambda z: abs(z - 24j))


def path(a, f=30):
    p = Paths(a)
    u, v = [p.ray(f, k, "all") for k in (1, -1)]
    return {k: u[k] + v[k] for k in ["K", "K0", "Kp", "Kf", "F", "C", "d", "dh", "Fh"]}


from scipy.optimize import least_squares

m6 = ("M6", 4, 0.1)
bs1 = ("BS1", 2, 0.001)
bs2 = ("BS2", 4, 0.1)
pairs = {
    "pole": (m6, bs1),
    "m2": (m6, ("M2", 2, 0.00005)),
    "splitters": (bs1, bs2),
    "bs2": (m6, bs2),
    "m8": (m6, ("M8", 4, 0.01)),
    "stiffness": (m6, bs1),
    "K_bs2": (m6, bs2),
}


def coating(r):
    return s.mod(ref, {("M6", 2): 0.999995 - r})


def adjust(a, pair, x):
    return s.mod(a, {(k, i): val(a, k, i) + z * w for (k, i, w), z in zip(pair, x)})


def tune(key, pair):
    fun = (lambda a: path(a)["K"] / 1e6) if key in ["stiffness", "K_bs2"] else pole
    target = fun(ref)
    bounds = np.array(
        [
            [(0.0000001 - val(ref, k, i)) / w, (0.99999 - val(ref, k, i)) / w]
            if i == 2
            else [-85 / w, 85 / w]
            for k, i, w in pair
        ]
    ).T
    if key in ("m2", "m8"):
        # Remote solutions from search.py, smallest |change of M6 tuning| modulo 180 degrees.
        init = (
            (10.10568308, 10**-3.75776582)
            if key == "m2"
            else (22.15112772, -0.29051389)
        )
        x = np.array([(z - val(ref, k, i)) / w for z, (k, i, w) in zip(init, pair)])
        bounds[0, 0] = -900
    else:
        x = np.zeros(2)
    for r in [0.15] if key in ("m2", "m8") else np.linspace(0.065695, 0.15, 21)[1:]:
        a = coating(r)

        def err(x):
            y = fun(adjust(a, pair, x)) - target
            return [y.real, y.imag]

        sol = least_squares(err, x, bounds=bounds, xtol=1e-12, gtol=1.0e-14, ftol=1e-12)
        x = sol.x
        if np.linalg.norm(sol.fun) > 1.0e-7:
            print("mismatch", key, r, sol.fun, x)
    assert np.linalg.norm(sol.fun) < 1.0e-7
    return adjust(a, pair, x)


def refine(b, pair):
    target = mode.exact(s.Net(ref), pole(ref))[0]

    def fun(x):
        a = adjust(b, pair, x)
        z, res, _ = mode.exact(s.Net(a), pole(a))
        assert res < 1.0e-8
        return [(z - target).real, (z - target).imag]

    sol = root(fun, [0.0, 0.0], tol=1e-9)
    assert np.linalg.norm(sol.fun) < 1e-8
    return adjust(b, pair, sol.x)
