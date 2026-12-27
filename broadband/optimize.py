from seven import *
from scipy.optimize import minimize

names = "BS H phi T8 p8 lo T4 mass".split()
sc = np.array([0.002, 2, 0.01, 0.0002, 0.001, 2, 0.00005, 5.0])
low = np.array([0.006, 15, 0.008, 0.001, -0.01, -220, 0.0006, 115])
high = np.array([0.13, 90, 0.8, 0.018, 0.145, -75, 0.00234, 200])
"""Use the floating-angle noise floor to reject impossible optical settings first."""


def run2(tag, init, b=1.0, ql=0.996, mt=0.992, T=8.5, P=3466000, ms=200.0, mult=1.0):
    start = json.loads((root / "inputs" / (init + ".json")).read_text())
    keys = names + (["T7", "p7"])
    scale = np.r_[sc, [0.00025, 0.001]]
    x = np.array(
        [start[j] if j in start else start[{"T7": "T8", "p7": "p8"}[j]] for j in keys]
    )
    fr = np.unique(np.r_[F[::6], F[:55:3]])
    B = profile(original("B"), fr)
    box = list(zip((low - x[:8]) / sc, (high - x[:8]) / sc))
    box[7] = ((120 - x[7]) / 5, (ms - x[7]) / 5)
    box += [
        ((0.001 - x[8]) / scale[8], (0.02 - x[8]) / scale[8]),
        ((-0.01 - x[9]) / 0.001, (0.20 - x[9]) / 0.001),
    ]

    def fun(z, report=False):
        d = dict(start, **dict(zip(keys, x + scale * z)), T=T, P=P)
        a = make(**d)
        y = profile(a, fr)
        # Design toward a simultaneous match. Penalize the worst violation and its width.
        beta = best(y, 0.45)
        q, t = budgets(y, beta)
        d["sq"] += beta
        qr = q / B["q"]
        tr = t / B["total"]
        h = resources(s.Net(a))
        if report:
            return d, (gm(q), gm(t), max(qr), max(tr), h["peak"], h["cap"])
        return 1e3 * (
            np.log(gm(q))
            + 0.7 * np.log(gm(t))
            + b
            * 10
            * (
                (
                    max(0.0, max(qr) - ql) ** 2
                    + 0.4 * np.sum(np.maximum(0.0, qr - ql) ** 2)
                )
                + mult
                * (
                    max(0.0, max(tr) - mt) ** 2
                    + 0.4 * np.sum(np.maximum(0.0, tr - mt) ** 2)
                )
            )
            + max(0.0, h["cap"] - 1) * 50
        )

    r = minimize(
        fun,
        np.zeros(len(x)),
        method="L-BFGS-B",
        bounds=box,
        options=dict(maxiter=140, eps=1.0e-5, maxls=35, ftol=3.0e-11),
    )
    d, z = fun(r.x, True)
    print(tag, r.nfev, np.round(z, 6), r.message, flush=True)
    (out / (tag + ".json")).write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    run2("P7b", "P7", b=30)
