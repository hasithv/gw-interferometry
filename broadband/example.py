"""Design a replacement coating, write three runnable decks and audit the result."""

import argparse
import numpy as np
import study, spring, sim, suite


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("reflectivity", type=float, help="M6 power fraction, e.g. 0.15")
    R = arg.parse_args().reflectivity
    W = study.features(study.ref)["W"]
    if not 0 < R < 0.999995 or abs(W.imag / W.real * (1 - R)) > 2 * np.sqrt(R):
        arg.error("No real phase on this branch. For removal see remove.py.")
    base = study.ref
    repaired = study.fix(base, R)
    for a, b in zip(base, repaired, strict=True):
        if a != b:
            print(b[1], " ".join(b[2:5]))
    for name, deck in [
        ("reference", base),
        ("changed", spring.coating(R)),
        ("repaired", repaired),
    ]:
        (suite.out / ("example-" + name + ".kat")).write_text(
            sim.scan(deck, n=300, lo=30, hi=5000)
        )
        p = suite.Net(deck)
        H, q = np.array([suite.numbers(p, p.response(f, True))[:2] for f in suite.F]).T
        Q = abs(q / H) * 1e25
        if name == "reference":
            Q0, H0 = Q, H
        print(
            f"{name:10s} 30 Hz ASD {Q[0]:.5f}   peak ASD error {max(abs(Q / Q0 - 1)):.5%}   peak signal error {max(abs(H / H0 - 1)):.5%}"
        )


if __name__ == "__main__":
    main()
