"""Common prescribed operating figures and finite test masses for the beam comparison."""

import os, sys, csv, json
from pathlib import Path

for var in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[var] = "1"
home = Path(__file__).resolve().parent
import asymmetric as av
import fields as t
from spatial import Grid, wl, k, np, norm, la, read, CubicSpline, data


def profile(name, g):
    with np.load(data / (name + ".npz")) as f:
        h, v = CubicSpline(f["r"], np.c_[f["h"], f["v"]])(g.r).T
        v *= g.weight
        return h, v / norm(v), int(f["ell"])


home = home / "fields"
from scipy.special import jn_zeros, jv
from scipy.optimize import minimize_scalar
from metrology.maps import measured

b = t.b
b.L = 4000.0
b.quantum.cache_clear()
t.GRIDS["refined"] = (160, 192, 85, 18, 14, 16, 21, 15, 17, 68, 30)
F = b.F
a0 = 0.225 * 16 / 17
ref = (32.10546485290644, 31.858566480798775, 0.3175)
names = ["C5", "Gauss", "H7", "Tao", "O4_c", "O12_c", "cone17"]


def save(name, rows):
    with (home / name).open("w", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(name):
    with (home / name).open() as f:
        return list(csv.DictReader(f))


def setup(name, res, stop=None):
    n, N, m = t.GRIDS[res][:3]
    orig = {"cone17": 0.17, "Tao": 0.17 * np.sqrt(4000 / 2998)}.get(name, a0)
    aperture = orig if stop is None else stop
    g = Grid(n, aperture)
    if aperture > 0.17:
        i = int(n * 0.17 / aperture) - 8
        from scipy.special import roots_legendre

        choices = []
        for lo, hi, nn in [(0.0, 0.17, i), (0.17, aperture, n - i)]:
            x, w = roots_legendre(nn)
            rr = lo + (x + 1) * (hi - lo) / 2
            choices.append((rr, w * rr * (hi - lo) / 2))
        g.r, g.b = map(np.concatenate, zip(*choices))
        g.x = g.r / g.a
        g.weight = np.sqrt(2 * np.pi * g.b)
        g.hc = k * g.r**2 / 2 / g.L
    if name == "C5":
        a = av.axis(name, g, N, m)
    elif name in ("Gauss", "Small"):
        # Solve the Gaussian g-factor equations at the requested pair of beam radii.
        wi, we = (b.WI, b.WE) if name == "Gauss" else (0.048, 0.054)
        h0 = np.sqrt(1 - (wl * g.L / (np.pi * wi * we)) ** 2)
        gi, ge = -h0 * we / wi, -h0 * wi / we
        r = np.linspace(0, g.a, 4097)
        H = r[:, None] ** 2 * (1.0 - np.array([gi, ge])) / (2 * g.L)
        make = av.build
        try:
            av.build = lambda *args: (r, H, np.exp(-((r / wi) ** 2)))
            a = av.axis(name, g, N, m)
        finally:
            av.build = make
        # Cropping the ETM perturbs the eigenmode. Keep the original check
        # for the reference plant and allow the physical shift for the crop.
        np.testing.assert_allclose(
            [1.0 / g.thin(a.u), 1.0 / g.thin(a.q)],
            [wi, we],
            rtol=2e-5 if stop is None else 5.0e-5,
        )
    else:
        if name.startswith("cone"):
            h, v = read(g, name)
            ell = 0
        elif name == "Tao":
            # Preserve g, Fresnel number and normalized phase profile.
            rc = 1596.9 * 4000 / 2998
            ell = 6
            w = np.sqrt(wl * g.L / np.pi / np.sqrt(1 - (1 - g.L / rc) ** 2))
            h = (
                g.r**2 / (2 * rc)
                + jv(0, np.outer(g.r / orig, jn_zeros(0, 4)))
                @ np.array([-7.776, -11.20, -24.34, -2.068])
                * 1e-9
            )
            v = g.LG(w, 0, ell)
        else:
            h, v, ell = profile(name, g)
        a = t.Axis(g, name, h, v, ell, N, m)
        a.q = a.u
    a.maps = lambda pair, method: np.stack(
        [measured(j, a.x, a.y, a0, 1.0, method) for j in pair]
    )
    return a


def symmetric(name):
    return name not in ("C5", "Gauss", "Small")


def maps(a, tag):
    if tag == "clean":
        return np.zeros((2, *a.shape))
    raw = t.static(a, "AB", "focus", 1.0)
    delta = (raw - t.static(a, "AB", "z6", 1.0)) / 0.99
    if tag == "noTrim":
        return raw - 0.95 * delta
    if tag == "z99":
        return raw - 0.99 * delta
    # Fit a bounded quadratic to each residual low-order end surface.
    x = a.g.x**2
    res = raw - 0.95 * delta
    for i in range(2):
        left = 0.05 * delta[i, 1].mean(axis=0)
        y = x - abs(a.q) ** 2 @ x
        c = -np.sum(abs(a.q) ** 2 * y * left) / np.sum(abs(a.q) ** 2 * y * y)
        res[i, 1] += np.clip(c, -8e-9, 8e-9) * y
    return res


def snapshot(a, H, tilt, sgn=-1):
    src = a.u * (a.g.r <= 0.17)
    src = src / norm(src)
    ang = t.tilt_sag(a, np.array([1.0, sgn]) * 5.0e-10 * tilt)
    driver = t.Driven if symmetric(a.name) else av.Asym
    arms = [driver(a, src, 0.0002) for _ in range(2)]
    for j, d in enumerate(arms):
        d.arm(H[j] + ang)
    return arms


def watts(arms, pr, sr=ref[2]):
    gain = t.dc(arms, dict(srm=sr, tpr=pr))[1]
    return 1e6 / gain.mean(), gain


def best(arms):
    return minimize_scalar(
        lambda z: watts(arms, z)[0],
        bounds=(0.01, 0.07),
        method="bounded",
        options=dict(xatol=1e-10),
    ).x


def case(arms, pr, sr=ref[2]):
    W, g = watts(arms, pr, sr)
    spot = max(max(abs(t.centroid(d.a, d.profile))) for d in arms) * 1e3
    return dict(
        need=W,
        actual=min(W, 340),
        MW=min(1, 340 / W),
        spot=spot,
        rt=np.mean([d.row["diffract"] for d in arms]),
        energy=max(d.row["energy_error"] for d in arms),
        phase=max(abs(d.row["lockerr"]) for d in arms),
    )


def survey(name, res, simple=False):
    a = setup(name, res)
    g = a.g
    tag = "AB"
    base = snapshot(a, maps(a, tag), 1)
    pr = best(base)
    np.savetxt(
        home / f"{name}_{res}_shape.csv",
        np.c_[g.r * 1e3, abs(a.u / g.weight) ** 2, abs(a.q / g.weight) ** 2],
        delimiter=",",
        comments="",
        header="r_mm,I_m2,E_m2",
    )
    rows = []
    for tag in ["AB"] if simple else ["AB", "clean", "z99", "noTrim"]:
        H = maps(a, tag)
        for angle in (
            [1, 3]
            if simple
            else [1, 3, -3, 0]
            if tag == "AB"
            else [0, 1, 3]
            if tag == "clean"
            else [1, 3]
        ):
            arms = snapshot(a, H, abs(angle), 1 if angle < 0 else -1)
            co = case(arms, pr)
            common = case(arms, 0.034)
            adaptive = best(arms)
            row = dict(
                name=name,
                res=res,
                tag=tag,
                tilt=angle,
                pr=pr,
                ap_mm=1000 * g.a,
                wI=1e3 / g.thin(a.u),
                wE=1e3 / g.thin(a.q),
                tail_ppm=1e6 * norm(a.u[g.r > 0.17]) ** 2,
                **co,
                alternative=adaptive,
                min_W=watts(arms, adaptive)[0],
                W034=common["need"],
            )
            rows.append(row)
            print(
                name,
                tag,
                angle,
                round(pr, 5),
                round(co["need"], 3),
                round(co["MW"], 4),
                round(co["spot"], 4),
                flush=True,
            )
            save(f"{name}_{res}_dc.csv", rows)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        survey(name, sys.argv[1], sys.argv[1] != "med")
