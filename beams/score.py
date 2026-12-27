"""Replay the same arm ports at requested powers, including GW gain and quantum radiation pressure."""

from layout import *
from scipy.optimize import minimize

import ports

ports.b = b


def readout_psd(x, k="bns", N=192):
    a, c = b._weight(k, N)
    rho = np.sqrt(a @ (1 / x))
    assert rho[-1] < 8
    return float(
        np.cbrt(
            np.interp(8 / rho, b.REF["orient"], np.linspace(1, 0, len(b.REF["orient"])))
            @ c
        )
    )


def metrics(v):
    r = b.ranges(v, 768)
    return dict(
        **r,
        low=readout_psd(np.where((F >= 10) & (F <= 30), v, 1.0), N=1536),
        **{
            f"ASD{k}": np.interp(k, F, np.sqrt(v))
            for k in (10, 20, 30, 50, 100, 200, 1000)
        },
    )


def dc(z, pr, sr):
    from types import SimpleNamespace

    arms = [SimpleNamespace(carrier=r, y=y) for r, y in zip(z["carrier"], z["scale"])]
    return watts(arms, pr, sr)


class Replay:
    def __init__(self, z, label, limit=1.0, unlimited=False):
        self.z = z
        self.label = label
        self.pr = float(z["pr"])
        self.limit = limit
        self.unlimited = unlimited
        demand, g = dc(z, self.pr, ref[2])
        np.testing.assert_allclose(z["demand"], demand, rtol=1e-10)
        self.need = demand * limit
        self.watts = self.need if unlimited else min(340.0, self.need)
        self.pp = g * self.watts
        self.base = z["psd"] - z["q"] ** 2
        self.coat = z["cb"] ** 2 + z["ct"] ** 2
        r = b.REF
        if label.startswith("Opt"):
            # The forecast is for the combined coating. It supplies no separate spot scaling.
            self.coat = r["optcoat"] ** 2
            self.base = (
                sum(r["opt" + k] ** 2 for k in ("gas", "seis", "nn", "sus", "sb", "st"))
                + self.coat
            )
        f = z["f0"]
        m = [
            [
                t.qs.motion(
                    (z["port"][i, j], z["displ"][i, j], z["vacuum"][i, j]),
                    freq,
                    self.pp[j],
                )
                for j in range(2)
            ]
            for i, freq in enumerate(f)
        ]
        y = dict(f0=f, p=self.pp, pr=self.pr, loss=z["loss"])
        for i, k in enumerate("RVH"):
            y[k] = np.array([[r[i] for r in row] for row in m])
        self.port = ports.Port({k: np.array([v]) for k, v in y.items()}, 0)

    def psd(self, x):
        q = self.port.psd(x)
        if self.label.startswith("Opt"):
            q = q * (b.REF["optq"] / b.REF["q"]) ** 2
        return self.base + q

    def tune(self):
        scale = np.sqrt(self.pp.mean() / 1e6)
        x0 = np.r_[np.array(ref[:2]) * scale, ref[2]]

        def loss(x):
            return -readout_psd(self.psd(x))

        opt = minimize(
            loss,
            x0,
            method="Nelder-Mead",
            bounds=[(15.0, 60.0), (15.0, 60.0), (0.25, 0.55)],
            options=dict(maxfev=260, xatol=0.0003, fatol=1e-6),
        )
        assert opt.nfev <= 260
        return min([opt.x, ref, x0], key=loss), opt.nfev, opt.success

    def score(self, x, stage, case):
        v = self.psd(x)
        # Verify the change in SR transmission does not materially disturb the nominal arm power balance.
        w, g = dc(self.z, self.pr, x[2])
        pp = (
            g * min(w * self.limit, 340.0) if not self.unlimited else g * w * self.limit
        )
        err = max(abs(pp / self.pp - 1))
        assert err < 2.0e-4, (self.label, err)
        return dict(
            name=self.label,
            case=case,
            stage=stage,
            need_W=self.need,
            main_W=self.watts,
            MW=self.pp.mean() / 1.0e6,
            offset_mm=self.z["offset"],
            armX_W=self.pp[0],
            armY_W=self.pp[1],
            pr=self.pr,
            gamma=x[0],
            delta=x[1],
            sr=x[2],
            dc_frac=err,
            rt_ppm=self.z["loss"],
            coat100=np.interp(100, F, np.sqrt(self.coat)),
            **metrics(v),
        )


def run(n):
    label = {"Gauss": "Asharp", "Small": "Opt_small"}.get(n, n)
    names = [label] + (["Opt"] if n == "Gauss" else [])
    for label in names:
        rows = []
        settings = []
        spectra = {"f": F}

        def record(k, r, stage, x):
            rows.append(r.score(x, stage, k))
            spectra[stage + "_" + k] = r.psd(x)

        for k in ("1", "3") if n == "Small" else ("1", "3", "s", "0"):
            with np.load(home / f"{n}_med_{k}.npz") as file:
                z = dict(file)
            assert z["vac"] < 1e-7 and z["adj"] < 5.0e-5
            r = Replay(z, label)
            full = Replay(z, label, 1.5)
            error = np.max(abs(r.port.psd(ref) / z["q"] ** 2 - 1))
            assert error < 3e-6, error
            if k == "1":
                x, ct, ok = r.tune()
                q, ft, qok = full.tune()
                for mode, v, u, g in [("tuned", x, ct, ok), ("power", q, ft, qok)]:
                    settings.append(
                        dict(
                            name=label,
                            stage=mode,
                            gamma=v[0],
                            delta=v[1],
                            sr=v[2],
                            calls=u,
                            success=g,
                        )
                    )
            record(k, r, "common", ref)
            record(k, r, "tuned", x)
            record(k, full, "power", q)
            if k == "3":
                for mode, port in [("recover", r), ("recover_power", full)]:
                    y, c, conv = port.tune()
                    settings.append(
                        dict(
                            name=label,
                            stage=mode,
                            gamma=y[0],
                            delta=y[1],
                            sr=y[2],
                            calls=c,
                            success=conv,
                        )
                    )
                    record(k, port, mode, y)
                target = Replay(z, label, 1.0, True)
                record(k, target, "uncapped", x)
            print(
                label,
                k,
                "Mpc",
                [(r["stage"], round(r["bns"], 2)) for r in rows if r["case"] == k],
                round(error, 12),
                flush=True,
            )
        save(f"{label}_range.csv", rows)
        save(f"{label}_tune.csv", settings)
        np.savez_compressed(home / (label + "_psd.npz"), **spectra)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
