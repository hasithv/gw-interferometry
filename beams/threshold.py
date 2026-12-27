"""Trace power cost along a line of increasing opposed tilt with fixed PR."""

from layout import *
from scipy.optimize import brentq


def run(n):
    a = setup(n, "med")
    H = maps(a, "AB")
    pr = float(load(n + "_med_dc.csv")[0]["pr"])
    samples = []

    def cost(theta):
        x = case(snapshot(a, H, theta), pr)
        samples.append(dict(name=n, tilt_nrad=theta, **x))
        save(n + "_tilt.csv", sorted(samples, key=lambda p: p["tilt_nrad"]))
        return x["need"] - 340.0

    v = cost(0)
    for j in range(1, 9):
        u = cost(j / 2)
        if v < 0 and u > 0:
            print(n, "340 W", brentq(cost, (j - 1) / 2, j / 2, xtol=0.0001), flush=True)
        v = u
    print(n, "end", u + 340, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
