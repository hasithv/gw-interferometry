"""Compare one power set point per design under a common source ceiling and three specified alignment cases."""

from score import *

labels = ["C5", "cone17", "H7", "O4_c", "Tao", "O12_c", "Asharp", "Opt"]
aliases = {"Asharp": "Gauss", "Opt": "Gauss"}
cases = ["1", "3", "s"]


def fields(label, k, res="med"):
    n = aliases.get(label, label)
    with np.load(home / f"{n}_{res}_{k}.npz") as file:
        return dict(file)


def run():
    data = []
    frozen = []
    checks = []
    shared = []
    for label in labels:
        zs = [fields(label, k) for k in cases]

        def worst(p):
            return max(dc(z, p, ref[2])[0] for z in zs)

        pr = minimize_scalar(
            worst, bounds=(0.01, 0.07), method="bounded", options=dict(xatol=1e-10)
        ).x
        goal = min(1.5, 340 / worst(pr))
        for k, z in zip(cases, zs):
            q = dict(z, pr=pr, demand=dc(z, pr, ref[2])[0])
            r = Replay(q, label, 0.5)
            if k == "1":
                x, count, ok = r.tune()
            s = r.score(x, "equal", k)
            assert abs(s["MW"] - 0.5) < 1.0e-6 and s["main_W"] < 340
            shared.append(dict(**s, calls=count, success=ok))
            if k == "3":
                print("equal", label, s["bns"], s["low"], s["main_W"], flush=True)
        for k, z in zip(cases, zs):
            q = dict(z, pr=pr, demand=dc(z, pr, ref[2])[0])
            r = Replay(q, label, goal)
            if k == "1":
                x, count, ok = r.tune()
            s = r.score(x, "firm", k)
            assert abs(s["MW"] - goal) < 1.0e-6
            data.append(dict(**s, calls=count, success=ok))
            print(
                label,
                k,
                round(goal, 4),
                round(s["main_W"], 3),
                round(s["bns"], 2),
                flush=True,
            )
        for stage in (
            "common",
            "tuned",
            "power",
            "uncapped",
            "recover",
            "recover_power",
        ):
            frozen.extend(
                [a for a in load(label + "_range.csv") if a["stage"] == stage]
            )
        for k in ("1", "3", "s", "0"):
            z = fields(label, k)
            r = Replay(z, label)
            checks.append(
                dict(
                    name=label,
                    case=k,
                    replay=np.max(abs(r.port.psd(ref) / z["q"] ** 2 - 1)),
                    adj=z["adj"],
                    vac=z["vac"],
                    solve=z["err"],
                    miss=z["miss"],
                )
            )
    save("firm.csv", data)
    save("ranges.csv", frozen)
    save("checks.csv", checks)
    save("equal.csv", shared)


if __name__ == "__main__":
    run()
