"""Recompute the two warm-target fields without additional thermal or control errors."""

from layout import *


def run(name, res, which):

    a = setup(name, res)
    pr = float(load(name + "_med_dc.csv")[0]["pr"])
    for case_id in which:
        tag, angle = {
            "1": ("AB", 1),
            "3": ("AB", 3),
            "0": ("clean", 0),
            "s": ("AB", -3),
            "u": ("noTrim", 3),
        }[case_id]
        arms = snapshot(a, maps(a, tag), abs(angle), 1 if angle < 0 else -1)
        demand, gain = watts(arms, pr)
        pp = gain * min(demand, 340.0)
        collect = {}
        orig = t.qs.motion

        def record(z, f, p, force=1.0):
            if force:
                collect.setdefault(f, []).append(z)
            return orig(z, f, p, force)

        t.qs.motion = record
        try:
            sm, y, rows, raw, prof = t.package(
                a, arms, pp, res, dict(srm=ref[2], fc=ref[:2], tpr=pr)
            )
        finally:
            t.qs.motion = orig
        z = dict(
            name=name,
            tag=tag,
            angle=angle,
            f0=np.array(list(collect)),
            p=pp,
            loss=np.mean([d.row["diffract"] for d in arms]),
            pr=pr,
            carrier=[d.carrier for d in arms],
            scale=[d.y for d in arms],
            miss=max(o["miss"] for o in rows),
            demand=demand,
            adj=sm["adjcheck"],
            vac=sm["maxvac"],
            err=sm["maxsolve"],
            offset=1000 * np.max([abs(t.centroid(a, x)) for x in prof]),
        )
        for i, key in enumerate(["port", "displ", "vacuum"]):
            z[key] = np.asarray([[a[i] for a in v] for v in collect.values()])
        assert np.all(np.diff(z["f0"]) > 0)
        print(
            "field",
            name,
            res,
            tag,
            angle,
            round(demand, 2),
            np.round(pp, 1),
            round(z["offset"], 4),
            round(b.ranges(y["psd"], 768)["bns"], 2),
            flush=True,
        )
        np.savez_compressed(home / f"{name}_{res}_{case_id}.npz", **z, **y)


if __name__ == "__main__":
    for n in sys.argv[3:]:
        run(n, sys.argv[1], sys.argv[2])
