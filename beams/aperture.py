"""Fit the same nominal surface on only 170 mm of clear radius. No radial compression."""

from layout import *


def run(n):
    a = setup(n, "med", stop=0.17)
    h = maps(a, "AB")
    p = best(snapshot(a, h, 1))
    rows = []
    for angle in (1, 3):
        u = snapshot(a, h, angle)
        z = case(u, p)
        opt = best(u)
        rows.append(dict(name=n, pr=p, angle=angle, **z, minW=watts(u, opt)[0]))
        print(
            n,
            angle,
            "need",
            z["need"],
            "best",
            rows[-1]["minW"],
            "offset",
            z["spot"],
            flush=True,
        )
    save(n + "_stop.csv", rows)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
