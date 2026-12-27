"""Generate physical settings, solve the delayed plant, and check the published benchmarks."""

import csv, argparse, json, hashlib
import numpy as np
import suite as s
import alternative, seven, stability, repairs, study, remove, sim


def save(name, rows):
    with (s.out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def reference(table):
    with (s.root / "reference" / (table + ".csv")).open() as f:
        return {r["name"]: r for r in csv.DictReader(f)}


def check(a, b, rtol=2e-5):
    np.testing.assert_allclose(a, np.asarray(b, dtype=float), rtol=rtol, atol=1e-8)


def p7():
    a = seven.make(**json.loads((s.root / "inputs/P7b.json").read_text()))
    for x, y in zip(a, s.inp("P7b"), strict=True):
        assert x[:2] == y[:2]
        for l, r in zip(x, y, strict=True):
            if l != r:
                check(float(l), float(r), 1e-7)
    return a


def controlled(deep):
    rows = []
    for k, expected in [
        ("P7b", [5.163, 6.044]),
        ("B", [5.692, 8.300]),
        ("Z", [5.855, 6.638]),
        ("Voyager", [6.482, 6.906]),
        ("N7M", [5.1909, 5.9614]),
        ("Fast7", [5.1950, 5.9520]),
        ("BMheavy", [5.2003, 5.9647]),
    ]:
        L = seven.build(p7()) if k == "P7b" else s.instance(k)
        g = s.F
        y = L.spectrum(g, L.paths(g))
        means = [s.gm(y[c]) for c in ["q", "total"]]
        unc = L.spectrum(g)
        mismatch = (
            seven.build(p7(), m=1e-4)
            if k == "P7b"
            else s.Locked(k, s.replace(s.common_settings(k), mismatch=1e-4))
        )
        stressed = mismatch.spectrum(g, L.paths(g))
        limits0 = dict(
            Q_raw=s.gm(unc["q"]),
            total_raw=s.gm(unc["total"]),
            total_mismatch=s.gm(stressed["total"]),
        )
        check(means, expected, 2e-4)
        check(
            y["total"] ** 2,
            sum(v**2 for j, v in y.items() if j not in ("f", "H", "total")),
            1e-10,
        )
        if k in ("P7b", "B"):
            reduced = seven.profile(L.p.a)
            check(seven.budgets(reduced), [reduced["q"], reduced["total"]], 1e-9)
            print(k, "reduced forecast", s.gm(reduced["q"]), s.gm(reduced["total"]))
        np.savez_compressed(s.out / (k + ".npz"), **y)
        limits = s.watts(L.p.a)
        limits.update(limits0)
        p = L.p
        arms = (
            ("M03_03", "M02_05")
            if k == "Voyager"
            else (("MB1_3_r", "MB2_2_d") if k == "Z" else ("M1", "M3"))
        )
        limits["X_MW"], limits["Y_MW"] = [
            abs(p.b[p.idx[m][1]]) ** 2 / 1e6 for m in arms
        ]
        p.fractional = True
        frac = L.spectrum(g, L.paths(g))
        p.fractional = False
        limits["total_fractional"] = s.gm(frac["total"])
        limits["total_no_laser"] = s.gm(
            np.sqrt(y["total"] ** 2 - y["amp"] ** 2 - y["freq"] ** 2)
        )
        limits.update(
            energy=L.p.L @ (abs(L.p.b) ** 2) / s.C,
            largest=max(L.p.mu),
            mass=sum(L.p.mu),
        )
        for j, cap in seven.red.caps.items():
            assert limits[j] < cap * (1 + 1e-7)
        test = stability.check(L, True) if deep else {}
        if deep:
            assert test["stable"], test
        rows.append(dict(name=k, Q=means[0], total=means[1], **limits, **test))
        print(
            k,
            "quantum and combined",
            *means,
            "stability",
            test.get("stable", "unchecked"),
            flush=True,
        )
    save("controlled", rows)


def free(full=False, kat=False):
    sweep = reference("sweep")
    controls = reference("springs")
    repair = reference("repairs")
    deletion = reference("deletion")
    settings = dict(
        base=study.ref,
        R07=study.s.mod(study.ref, {("M6", 2): 0.929995}),
        bare=repairs.coating(0.15),
        joint=study.fix(study.ref, 0.15),
    )
    if full:
        settings.update(repairs.settings())
        settings["spring_independent"] = alternative.solve()
        repair["spring_independent"] = reference("alternative")["spring_independent"]
    settings.update(remove.removal())
    settings.update(P7b=p7(), Voyager=s.optics("Voyager"))
    if full:
        settings.update({k: a for k, group, _, a in study.designs() if group != "base"})
    forecasts = []
    for k, a in settings.items():
        deck = s.out / (k + ".kat")
        deck.write_text(s.scan(a, n=300, lo=30, hi=5000))
        p = s.Net(a)
        h, q = (
            study.mode.numbers(p, study.mode.one(p, 30))[:2]
            if k != "Voyager"
            else (1, np.nan)
        )
        f = (
            study.features(a)
            if k not in ("Voyager", "P7b", "drop", "noaxes", "dark", "dc")
            else {}
        )
        forecasts.append(
            dict(
                name=k,
                predQ30=abs(q / h) * 1e25,
                sha=hashlib.sha256(deck.read_bytes()).hexdigest(),
                **f,
            )
        )
    save("predictions", forecasts)
    output = []
    parents = {}
    for record in forecasts:
        k = record["name"]
        deck = s.out / (k + ".kat")
        assert record["sha"] == hashlib.sha256(deck.read_bytes()).hexdigest()
        a = s.parse(deck)
        p = s.Net(a)
        # Keep the manuscript's dense residual check, and 301 points for the original sweep.
        dense = (
            k
            in (
                "base",
                "joint",
                "bare",
                "dc",
                "drop",
                "dark",
                "noaxes",
                "bs2",
                "m8",
                "m2",
                "splitters",
            )
            or k in repair
        )
        n = 2400 if dense else 300
        f = np.geomspace(30.0, 5000.0, n + 1)
        if kat:
            v = sim.sim(a, n=n, lo=30, hi=5000, full=False)
            check(v["f"], f)
            H = v["H"]
            Q = abs(v["q"] / H) * 1e25
        else:
            H, q = np.array([s.numbers(p, p.response(i, True))[:2] for i in f]).T
            Q = abs(q / H) * 1e25
        if k == "base":
            H0, Q0 = H, Q
        parent = sweep.get(k, {}).get("target", "B")
        if parent == k:
            parents[k] = (H, Q)
        baselineH, baselineQ = (
            parents[parent] if parent != "B" else (H0[:: 2400 // n], Q0[:: 2400 // n])
        )
        err = max(abs(Q / baselineQ - 1))
        herr = max(abs(H / baselineH - 1))
        y = s.numbers(p, p.response(30, True))
        check(abs(y[1] / y[0]) * 1e25, Q[0])
        d = study.clamped(p, 30)[2] * 1e25 / abs(y[0])
        m = y[2] * 1e25 / abs(y[0]) - d
        row = dict(
            name=k,
            target=parent,
            Q30=Q[0],
            maxQ=err,
            maxH=herr,
            d_re=d.real,
            d_im=d.imag,
            m_re=m.real,
            m_im=m.imag,
            residual=abs(d + m),
            **s.watts(a),
        )
        if k in repair or k in ("m2", "bs2", "m8", "splitters"):
            data = repair[k] if k in repair else controls[k + "_exact"]
            z, res, _ = s.exact(p, repairs.pole(a))
            assert res < 1e-7
            check(z.imag, data.get("fullRing", data.get("ring")))
            check(-z.real, data.get("fullDecay", data.get("decay")))
            row.update(ring=z.imag, decay=-z.real)
            check(Q[0], data["q30"])
            # The four spring controls were archived on a 301-point grid.
            archive_err = err if k in repair else max(abs(Q[::8] / Q0[::8] - 1))
            check(archive_err, data["maxQ"], 0.001)
        if k in ("drop", "dc", "dark", "noaxes"):
            r = deletion["two-" + ("keep" if k == "dark" else k)]
            check([Q[0], err, herr], [r["q30"], r["qerr"], r["Herr"]], 0.001)
        if k in sweep or k == "R07":
            r = sweep["r070000x" if k == "R07" else k]
            check([Q[0], err, herr], [r["Q30kat"], r["Qerr"], r["Herr"]], 0.001)
        if k in ("base", "dc", "drop", "bare", "joint", "P7b", "Voyager"):
            np.savez_compressed(s.out / ("free-" + k + ".npz"), f=f, H=H, q=Q)
        output.append(row)
        if len(output) < 29 or len(output) % 20 == 0:
            print(k, Q[0], err, flush=True)
    save("free", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="add spring repairs, coatings, angles, omission tests and retuned parents",
    )
    parser.add_argument(
        "--kat", action="store_true", help="use FINESSE 2 for the free spectra"
    )
    parser.add_argument(
        "--stability", action="store_true", help="also check feedback poles and winding"
    )
    args = parser.parse_args()
    free(args.full, args.kat)
    controlled(args.stability)
