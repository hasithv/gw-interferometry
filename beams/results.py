"""Check the blog tables from the integrated spectra. Export readable data and plotting arrays."""

from evaluate import fields, aliases, labels
from score import home, load, save, F, setup, b, np, dc, Replay


def select(n, stage, case="3"):
    table = stage if stage in ("equal", "firm") else "ranges"
    (row,) = [
        q
        for q in load(table + ".csv")
        if (q["stage"], q["name"], q["case"]) == (stage, n, case)
    ]
    return row


def spectra(n, stage):
    z = fields(n, "3")
    row = select(n, stage)
    pr = float(row["pr"])
    q = dict(z, pr=pr, demand=dc(z, pr, 0.3175)[0])
    y = Replay(q, n, float(row["MW"])).psd(
        [float(row[k]) for k in ("gamma", "delta", "sr")]
    )
    np.testing.assert_allclose(b.ranges(y, 768)["bns"], float(row["bns"]), rtol=1e-8)
    return np.sqrt(y)


def run():
    rows = []
    curves = dict(Hz=F)
    for n in labels:
        v = aliases.get(n, n)
        data = load(v + "_med_dc.csv")
        d = data[0]
        radius, I, E = np.loadtxt(
            home / (v + "_med_shape.csv"), skiprows=1, delimiter=","
        ).T
        a = setup(v, "med")
        np.testing.assert_allclose(radius, a.g.r * 1000)
        area = []
        for profile, k in zip((I, E), ("wI", "wE")):
            np.testing.assert_allclose(a.g.weight**2 @ profile, 1, rtol=1e-8)
            area.append(1e4 / (a.g.weight**2 @ profile**2))
            np.testing.assert_allclose(
                area[-1], np.pi * float(d[k]) ** 2 / 100, rtol=1e-8
            )
        for mode in ("tuned", "firm", "equal"):
            curves[n + "_" + mode] = spectra(n, mode)
        row = select(n, "tuned")
        total = np.interp(100, F, curves[n + "_tuned"])
        np.testing.assert_allclose(total, float(row["ASD100"]), rtol=1e-8)
        held = select(n, "firm")
        eq = select(n, "equal")
        rows.append(
            dict(
                design=n,
                input_mm=d["wI"],
                end_mm=d["wE"],
                input_cm2=area[0],
                end_cm2=area[1],
                target_W=row["need_W"],
                actual_MW=row["MW"],
                brownian100=np.interp(100, F, fields(n, "3")["cb"])
                if n != "Opt"
                else "",
                total100=total,
                target_Mpc=row["bns"],
                equal_W=eq["main_W"],
                equal_Mpc=eq["bns"],
                held_MW=held["MW"],
                held_Mpc=held["bns"],
                held_low_Mpc=held["low"],
            )
        )
        if n == "C5":
            np.testing.assert_allclose(
                [
                    *area,
                    1e25 * rows[-1]["brownian100"],
                    total * 1e25,
                    float(row["need_W"]),
                ],
                [548.0784, 809.7092, 4.43009, 9.06592, 304.8642],
                rtol=0.0001,
            )
        print(
            n,
            *(
                round(float(rows[-1][k]), 3)
                for k in ("target_Mpc", "equal_Mpc", "held_Mpc")
            ),
        )
    for n, expected in {
        "C5": [698.67, 657.91, 704.58],
        "cone17": [295.19, 651.61, 658.60],
        "Asharp": [439.44, 428.22, 444.01],
        "Opt": [602.28, 576.37, 613.10],
        "O12_c": [632.89, 602.441, 642.73],
        "Tao": [621.33, 592.44, 631.82],
        "H7": [689.0, 649.8, 692.9],
        "O4_c": [631.49, 601.248, 642.11],
    }.items():
        r = next(row for row in rows if row["design"] == n)
        actual = np.array(
            [float(r[k]) for k in ("target_Mpc", "equal_Mpc", "held_Mpc")]
        )
        mask = np.array(expected) > 0
        np.testing.assert_allclose(
            actual[mask], np.array(expected)[mask], atol=0.25, rtol=0
        )
    save("comparison.csv", rows)
    np.savez_compressed(home / "curves.npz", **curves)


if __name__ == "__main__":
    run()
