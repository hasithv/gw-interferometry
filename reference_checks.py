"""Verify the worked examples in the two reports from decks and exported tables."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "broadband"))
import study
import spring
from two_pump_paths import Paths


def rows(src, name):
    with (src / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def loss(deck, inner, outer):
    s = study.s
    u, v = abs(s.amp(deck, outer)), abs(s.amp(deck, inner))
    eps = 1 - study.val(deck, inner, 3)
    return (s.C / (4 * np.pi * 4000)) * (
        (v - eps * u) / (v + eps * u) + (1 - v * u) / (1 + v * u)
    )


def ports(net, f):
    """Drive M6 and the squeeze port separately. Read at M6 and just before BS3."""
    j = net.ns["m6b"]
    propagation = np.exp(-2j * np.pi * f * net.L / study.s.C)[:, None] * net.P
    matrix = np.eye(net.n) - net.S @ propagation
    matrix[j] = 0
    matrix[j, j] = 1
    source = np.eye(net.n)[:, [j, net.ns["nSQ"]]]
    # Rows give v and the readout input. Columns impose u and n respectively.
    return propagation[[j, net.ns["readout"]]] @ np.linalg.solve(matrix, source)


def analytical_ports(deck, f):
    """Upper-sideband path sums, with rows (v, readout) and columns (u, n)."""

    def rt(label):
        return study.s.amp(deck, label), 1j * np.sqrt(study.val(deck, label))

    (r7, t7), (r8, t8), (r9, t9) = map(rt, ("M7", "M8", "M9"))
    p = np.exp(-2j * np.pi * f / study.s.C)
    D = np.exp(-2j * np.pi * f * study.val(deck, "filter") / study.s.C)
    link = p**2 * rt("BS4")[0]
    N = 1 - r7.conjugate() * r8.conjugate() * D**2
    f7 = r7 + t7**2 * r8.conjugate() * D**2 / N
    f8 = r8 + t8**2 * r7.conjugate() * D**2 / N
    cross = t7 * t8 * D / N
    N9 = 1 - r9.conjugate() * link**2 * f7
    U = t9 * link * cross / N9
    R = p**6 * rt("BS2")[0]
    return np.array(
        [
            [R * U, p**4 * (f8 + r9.conjugate() * (link * cross) ** 2 / N9)],
            [R * (r9 + t9**2 * link**2 * f7 / N9), p**4 * U],
        ]
    )


def check_repair():
    s = study.s
    old = study.ref
    new = study.fix(old, 0.15)
    trial = s.mod(new, {(k, 2): study.val(old, k) for k in ("L1", "L2")})
    a, b, c = map(study.features, (old, trial, new))
    scale = a["J"] / b["J"]
    np.testing.assert_allclose(
        [c[k] for k in ("W", "b", "J")], [a[k] for k in ("W", "b", "J")], rtol=1e-10
    )
    for k in ("L1", "L2"):
        np.testing.assert_allclose(study.val(new, k), scale * study.val(old, k))
    for label, deck, x in zip(
        ("original", "trial", "repair"), (old, trial, new), (a, b, c)
    ):
        dx, dy = loss(deck, "M2", "M1"), loss(deck, "M4", "M3")
        print(
            label, "gamma, W, J, delta_X, delta_Y:", x["gamma"], x["W"], x["J"], dx, dy
        )
        np.testing.assert_allclose(dx, dy, atol=3e-9, rtol=0)
        np.testing.assert_allclose(x["nu"], -np.angle(x["gamma"] + x["W"]), atol=1e-12)
    dnu = c["nu"] - a["nu"]
    np.testing.assert_allclose(
        [scale, c["gamma"] / a["gamma"], np.degrees(dnu)],
        [0.999999579, 0.745473, -0.196255],
        atol=6e-7,
    )
    dalpha = c["alpha"] - a["alpha"]
    rotations = np.exp(1j * np.array([[2 * dnu, dalpha + dnu], [dnu - dalpha, 0.0]]))
    print(
        "Pump multiplier, gamma ratio, phase shift (deg):",
        scale,
        c["gamma"] / a["gamma"],
        np.degrees(dnu),
    )
    # Deliberate counterexample to scaling only by the bandwidth ratio.
    wrong = s.mod(
        trial,
        {(k, 2): study.val(old, k) * c["gamma"] / a["gamma"] for k in ("L1", "L2")},
    )
    np.testing.assert_allclose(study.features(wrong)["J"] / a["J"], 0.745473, atol=6e-7)
    print("J / J_target using bandwidth alone:", study.features(wrong)["J"] / a["J"])
    paths = [Paths(d) for d in (old, new)]
    nets = [s.Net(d) for d in (old, new)]
    errors = []
    for f in np.geomspace(30, 5000, 101):
        B = [p.ray(f, 1, "all")["B"] for p in paths]
        before, after = [ports(n, f) for n in nets]
        for deck, full in zip((old, new), (before, after)):
            np.testing.assert_allclose(
                analytical_ports(deck, f), full, atol=2e-12, rtol=1e-10
            )
        np.testing.assert_allclose(after, before * rotations, atol=1e-12, rtol=1e-10)
        direct = [before[0, 0], after[0, 0]]
        np.testing.assert_allclose(B, direct, atol=2e-12, rtol=1e-10)
        errors.append(abs(B[1] / B[0] * np.exp(-2j * dnu) - 1))
    np.testing.assert_allclose(errors, 0, atol=1e-10)
    print("Maximum complex return-ratio error:", max(errors))


def check_springs():
    """Compare delayed path sums to the reduced model, in kN/m at 30 Hz."""
    for deck, local, total in [
        (study.ref, 171.6 - 21.8j, 1166.0 + 289.8j),
        (spring.coating(0.07), 174.9 - 21.8j, 1149.6 + 285.8j),
        (spring.coating(0.15), 213.9 - 20.3j, 930.4 + 228.0j),
        (study.fix(study.ref, 0.15), 171.6 - 21.8j, 1166.0 + 289.8j),
    ]:
        path = spring.path(deck, 30.0)
        inside = (path["K0"] + path["Kp"]) / 1000
        whole = path["K"] / 1000
        np.testing.assert_allclose([inside, whole], [local, total], atol=0.071)
        np.testing.assert_allclose(inside + path["Kf"] / 1000, whole)
        x = study.features(deck)
        W = x["W"]
        q = loss(deck, "M4", "M3") + 30j
        reduced = x["J"] * W.imag / ((q + W.real) ** 2 + W.imag**2)
        np.testing.assert_allclose(reduced / 1000, inside, rtol=4e-5)
        np.testing.assert_allclose(study.predict(deck)[0](30) / 1000, whole, rtol=5e-5)
        print(
            "Local, filter contribution, total (kN/m):", inside, whole - inside, whole
        )
    np.testing.assert_allclose(
        spring.pole(study.ref), -5.49796 + 23.94019j, rtol=0, atol=1e-5
    )


def check_tables(src):
    free = {r["name"]: r for r in rows(src, "free")}
    for k, expected in {
        "base": (179.566, 0.772, 2.602),
        "R07": (178.061, 4.397, 5.055),
        "bare": (162.351, 69.453, 69.509),
    }.items():
        r = free[k]
        d, m = [complex(float(r[t + "_re"]), float(r[t + "_im"])) for t in ("d", "m")]
        np.testing.assert_allclose(abs(d + m), float(r["residual"]))
        np.testing.assert_allclose(
            [np.degrees(np.angle(m / d)), abs(d + m), float(r["Q30"])],
            expected,
            atol=0.00051,
            rtol=0,
        )
        print(
            k,
            "phase (deg), residual, total:",
            np.degrees(np.angle(m / d)),
            abs(d + m),
            r["Q30"],
        )
    for name, expected in {
        "joint": (2.60307, 0.02882, 0.01202),
        "dc": (2.59997, 0.09033, 0.01434),
    }.items():
        row = free[name]
        np.testing.assert_allclose(
            [float(row["Q30"]), 100 * float(row["maxQ"]), 100 * float(row["maxH"])],
            expected,
            rtol=0,
            atol=0.0000051,
        )
    with np.load(ROOT / "beams" / "reference.npz") as r:
        idx = np.argmin(abs(r["f"] - 725))
        np.testing.assert_allclose(
            [r["f"][idx], r["sus"][idx] * 1e24, r["q"][idx] * 1e24],
            [724.70, 7.86, 0.89],
            atol=0.005,
        )
    spectra = np.genfromtxt(src / "beam-spectra.csv", names=True, delimiter=",")
    f = spectra["Hz"]
    mid = (f >= 30) & (f <= 300)
    for name, values in {
        "C5": [2.556, 1.304, 0.894, 0.838, 0.859],
        "cone17": [2.514, 1.337, 1.004, 1.007, 1.093],
        "O12_c": [2.712, 1.477, 1.026, 0.901, 0.884],
        "Opt": [2.792, 1.567, 1.099, 0.952, 0.922],
    }.items():
        actual = np.interp([30, 50, 100, 200, 300], f, spectra[name + "_firm"] * 1e24)
        np.testing.assert_allclose(actual, values, rtol=0, atol=0.00051)
    for name in ("cone17", "Opt", "O12_c"):
        ratio = spectra["C5_firm"] / spectra[name + "_firm"]
        np.testing.assert_equal(mid.sum(), 909)
        np.testing.assert_equal(
            np.count_nonzero(ratio[mid] < 1), 833 if name == "cone17" else 909
        )
        print(name, "C5 lower on", np.count_nonzero(ratio[mid] < 1), "of", mid.sum())
        if name == "cone17":
            (i,) = np.where((np.diff(np.sign(ratio - 1)) != 0) & mid[:-1])[0]
            np.testing.assert_allclose(f[i : i + 2], [36.3262, 36.4184], atol=0.0001)
            print("Crossover bracket (Hz):", f[i : i + 2])
    for label in ("C5", "cone17"):
        t = rows(ROOT / "beams" / "fields", label + "_tilt")
        closest = min(t, key=lambda x: abs(float(x["need"]) - 340))
        np.testing.assert_allclose(float(closest["need"]), 340, atol=0.05)
        np.testing.assert_allclose(
            float(closest["tilt_nrad"]), 3.59 if label == "C5" else 1.53, atol=0.005
        )
        print(label, "tilt near 340 W (nrad):", closest["tilt_nrad"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="use freshly reproduced tables"
    )
    args = parser.parse_args()
    check_repair()
    check_springs()
    check_tables(ROOT / ("replay" if args.replay else "results"))
