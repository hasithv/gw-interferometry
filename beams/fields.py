"""Solve a locked, perturbed pair of optical cavities and the readout pressure."""

from spatial import *
from metrology.maps import HOLDOUT
import side as qs
import budget as b
import finite
from side import t, r, dm, mag, inn
from scipy.sparse.linalg import LinearOperator, gmres
from types import SimpleNamespace
from scipy.interpolate import PchipInterpolator

ARM = 1.5e6


class Axis(Polar):
    """Symmetric cold design, arbitrary physical errors. Never invert the cold optical pole."""

    def __init__(self, g, name, h, v, ell, N, mmax):
        self.g, self.name, self.h, self.ell = g, name, h, ell
        self.e, self.u, _ = g.mode(h, ell, v)
        self.x, self.y = xy(g, N)
        self.shape = (2, N, g.n)
        self.M = M = min(mmax, (N - 1) // 2)
        token = np.exp(1j * (g.hc - k * h))
        p = packs(g, M)
        self.bloc = []
        for i in range(0, M + 1, 16):
            pos = np.arange(i, min(i + 16, M + 1))
            ix = np.r_[pos, N - pos[pos > 0]]
            side = np.minimum(ix, N - ix)
            ns = max(len(p[j][0]) for j in side)
            B = np.zeros((len(ix), g.n, ns), complex)
            d = np.zeros((len(ix), ns), complex)
            for j, m in enumerate(side):
                eig, E = p[m]
                B[j, :, : E.shape[1]] = token[:, None] * E
                d[j, : len(eig)] = eig
            self.bloc.append((ix, B, d, None))


class Driven(qs.Spatial):
    """Drive the cavity without selecting a perturbed transverse eigenvalue.
    The lock holds imag(launch^H intracavity-field)=0 within the linewidth.
    """

    def __init__(self, a, src, loss):
        self.a = a
        self.d = SimpleNamespace(
            a=a, b=np.sqrt(1.0 - b.ARM0 * 1e-6), q=np.exp(-1j * np.angle(a.e))
        )
        self.d.P = lambda y: Drive.P(self.d, y)
        self.d.R = r * self.d.b
        self.blocks = []
        for ix, B, D, W in a.bloc:
            F = D[:, :, None] * self.d.q * (B.transpose(0, 2, 1) @ B)
            self.blocks.append((ix, B, F, D * self.d.q))
        self.x0 = np.zeros(a.shape[1:], complex)
        self.x0[a.ell] = (
            src * np.exp(-1j * np.angle(np.vdot(a.u, src))) * np.sqrt(1 - loss)
        )
        self.errors = []
        self.phase = 0.0

    def arm(self, H, src=None, fields=True, lens=0.0):
        a = self.a
        H = H - (H.mean(axis=1) @ abs(a.u) ** 2)[:, None, None]
        self.d0, d1 = np.exp(-1j * k * H)
        self.d2 = d1 * d1
        X = self.x0
        # Matched modal extraction in the fixed laboratory basis. In the reciprocal
        # radial relay, both arms incur the *same* radial phase on the return pass.
        self.v = dm(X, np.exp(1j * k * lens))
        Y = np.zeros_like(X)
        Y[-a.ell] = X[a.ell]
        self.w = np.roll(dm(Y, np.exp(1j * k * lens))[::-1], 1, axis=0)
        # Counterexample: a one-Gaussian-port reciprocal mode converter.
        wrong = np.roll(self.v[::-1], 1, axis=0)
        slope = 1 / (1 - self.d.R * abs(a.e) ** 2) - 1
        for j in range(8):
            self.alpha = np.exp(1j * self.phase)
            y = t * self.resolvent(1.0)
            lockerr = np.angle(inn(self.v, y))
            if abs(lockerr) < 1e-8:
                break
            self.phase -= lockerr / slope
        if abs(lockerr) > 2e-7:
            raise RuntimeError(("phase lock", self.phase, lockerr))
        self.y = mag(y)
        self.u = y / self.y
        returned = (t * y - self.v) / r
        q = np.sum(self.w * returned)
        self.carrier = abs(q)
        self.w *= np.exp(-1j * np.angle(q))
        z = dm(y, self.d0)
        E = self.d.P(z)
        ret = self.d.P(dm(E, self.d2))
        eta = energy(ret) / self.y**2
        pureloss = 1 - self.d.b**2 * eta
        required = (1 - self.carrier**2) / self.y**2
        closure = abs(energy(self.v) - energy(returned) - pureloss * self.y**2)
        p = normalized(np.stack([z, E]))
        intensity = abs(np.fft.ifft(p, axis=1) * a.shape[1] / a.g.weight) ** 2
        self.profile = intensity.transpose(0, 2, 1)
        self.field = p
        self.row = dict(
            diffract=(1 - eta) * 1.0e6,
            input=1 - abs(inn(self.v, self.u)) ** 2,
            output=1 - abs(np.sum(self.w * self.u)) ** 2,
            watts=4.0e6 * required,
            overhead=(required - pureloss) * 1.0e6,
            stoprelay=1 - energy(self.v),
            returned=self.carrier**2,
            naive_return=abs(np.sum(wrong * returned)) ** 2,
            gain=self.y**2,
            retro=mag(self.u[-a.ell]) ** 2,
            lockHz=self.phase * a.g.fsr / (2 * np.pi),
            lockerr=lockerr,
            residual=self.errors[-1],
            energy_error=closure,
        )
        if closure > 1.0e-7 or self.carrier > 1:
            raise ArithmeticError(self.row)
        return self.row, self.profile


# N_radial, N_theta, Fourier cutoff, heat radial/axial/order, FDT radial/axial/order,
# FDT refined axisymmetric radial/axial. Different meshes distinguish convergence from fabrication.
GRIDS = {
    "smoke": (96, 112, 49, 12, 10, 12, 14, 10, 12, 22, 14),
    "med": (132, 176, 80, 16, 12, 14, 20, 14, 16, 48, 25),
    "hi": (176, 256, 100, 22, 16, 20, 24, 18, 22, 56, 28),
    "fine": (220, 320, 110, 24, 18, 24, 26, 20, 26, 60, 30),
}
F = b.F
COARSE = np.array(
    [
        3.0,
        5,
        7,
        9,
        10,
        12,
        15,
        18,
        20,
        23,
        26,
        28,
        30,
        32,
        34,
        36,
        38,
        40,
        42,
        45,
        48,
        50,
        55,
        60,
        65,
        70,
        75,
        80,
        90,
        100,
        115,
        130,
        150,
        180,
        220,
        260,
        300,
        350,
        400,
        500,
        600,
        700,
        800,
        900,
        1000,
        1100,
        1200,
        1350,
        1500,
        1750,
        2000,
        2250,
        2500,
        2750,
        3000,
        3500,
        4000,
        4500,
        5000,
        5500,
        6000,
    ]
)


def freqs(res):
    if res == "smoke":
        return np.array(
            [3, 10, 20, 30, 40, 50, 100, 200, 500, 1000, 2000, 3000, 6000.0]
        )
    if res == "med":
        return COARSE
    if res == "hi":
        return np.unique(np.r_[COARSE, np.sqrt(COARSE[1:] * COARSE[:-1])])
    return np.unique(
        np.r_[COARSE, np.geomspace(3, 6000, 161), np.arange(600, 6000, 30)]
    )


def adjoint(arm):
    """Static transverse pressure sensed at the output phase, including the matched return port."""
    a = arm.a
    g = a.g
    d = arm.d
    y = arm.u * arm.y

    def E(x):
        return dm(d.P(dm(x, arm.d0)), arm.d2**0.5)

    def spatial(x):
        return np.fft.ifft(x, axis=0) * x.shape[0] / g.weight

    # Solve backward in physical coordinates by transposing using m <-> -m.
    # The carrier phase was already divided out in w.
    v0 = arm.v
    back = arm.v = np.roll(arm.w[::-1], 1, axis=0)
    yb = t * arm.resolvent(1.0)
    arm.v = v0
    I = (spatial(yb) * spatial(y - t * v0) + spatial(y) * spatial(yb - t * back)) * 0.5
    J = r * arm.alpha * d.b * spatial(E(yb)) * spatial(E(y))
    raw = np.stack([I, J]).transpose(0, 2, 1).real
    norm = raw.mean(-1) @ g.weight**2
    pp = raw / norm[:, None, None]
    errors = []
    for i in range(2):
        old = arm.d0, arm.d2
        test = (
            0.3 * a.x / g.a
            + 0.1 * a.y / g.a
            + g.x**2
            + 0.3 * np.cos(12 * np.arctan2(a.y, a.x))
        )
        c = 1.0e-12
        out = []
        for sign in (1, -1):
            pert = np.exp(-1j * k * sign * c * test)
            arm.d0 = old[0] * (pert if i == 0 else 1)
            arm.d2 = old[1] * (pert**2 if i == 1 else 1)
            y1 = t * arm.resolvent(1.0)
            out.append(np.sum(arm.w * (t * y1 - v0) / r))
        arm.d0, arm.d2 = old
        slope = ((out[0] - out[1]) / (2 * c)).imag
        pred = -2 * k / r * ((raw[i] * test.T).mean(-1) @ g.weight**2)
        errors.append(slope / pred - 1)
    if max(abs(np.array(errors))) > 5.0e-5:
        raise ArithmeticError(("adjoint", errors))
    return pp, dict(
        adjoint_gain=norm[0] / norm[1],
        adj_deriv_err=max(abs(np.array(errors))),
        adj_vs_I=np.sqrt(
            np.sum((pp - arm.profile) ** 2 * g.b[None, :, None])
            / np.sum(arm.profile**2 * g.b[None, :, None])
        ),
    )


def fdt(a, pp, res):
    """Finite mirror FDT. Resolve azimuthal corrections, refine dominant m=0, normalize to A#."""
    nr, nz, M, nh, zh = GRIDS[res][6:]
    v = []
    for tag, w, p in zip(("I", "E"), (b.WI, b.WE), pp):

        def eval_(p, r, z, m=0):
            return finite.evaluate(a.g.r, p, nr=r, nz=z, wref=w, mmax=m)

        rec = eval_(p, nr, nz, M)
        avg = p.mean(axis=-1)
        lo, hi = eval_(avg, nr, nz), eval_(avg, nh, zh)
        for key in (
            "sub",
            "ste",
            "subsurf",
            "coat_" + tag,
            "to_" + tag,
            "bulk_" + tag,
            "shear_" + tag,
        ):
            rec[key] = rec[key] + hi[key] - lo[key]
            assert rec[key] > 0, (key, rec[key])
        v.append(rec)
    x = b.combine(*v)
    for key in ["bulk", "shear"]:
        x[key] = np.sqrt(
            sum(
                rec[key + "_" + t] * w
                for t, rec, w in zip("IE", v, [b.ITM["cb"], 1 - b.ITM["cb"]])
            )
        )
    x["miss"] = max(o["miss"] for o in v)
    return x


def combine(p):
    return {key: np.sqrt(sum(q[key] ** 2 for q in p) / 2.0) for key in p[0]}


def dc(arms, cfg):
    R = qs.mix @ np.diag([s.carrier for s in arms]) @ qs.mix.T
    T = cfg["tpr"]
    feedback = np.diag(
        [-np.sqrt((1 - cfg["srm"]) * (1 - b.SEC0 * 1.0e-6)), np.sqrt(1 - T)]
    )
    amp = qs.mix.T @ np.linalg.solve(np.eye(2) - feedback @ R, [0, np.sqrt(0.75 * T)])
    gain = amp**2 * np.array([s.y**2 for s in arms])
    return ARM / gain.mean(), gain


def noise(arms, pp, res, cfg):
    """Independently resolve both arms at +/-f. Reference ratio uses full scalar calibration."""
    freq = freqs(res)
    raw = []
    old = b.SRM, b.FC
    b.SRM, b.FC = cfg["srm"], tuple(cfg["fc"])
    try:
        for f in freq:
            pairs = [qs.quadratures(arm, f) for arm in arms]
            vmin = min(np.linalg.eigvalsh(t[2]).min() for t in pairs)
            if vmin < -5e-9:
                raise ArithmeticError(("negative sideband PSD", f, vmin))

            def calc(force):
                return qs.estimate(
                    f,
                    qs.recycled(
                        [qs.motion(z, f, p, force) for z, p in zip(pairs, pp)],
                        f,
                        cfg["tpr"],
                    ),
                )

            q, sq, sig, unsq = calc(1.0)
            closure = calc(0.0)[-1] - 1
            if abs(closure) > 1e-7:
                raise ArithmeticError(("vacuum closure", f, closure))
            raw.append(
                dict(
                    hz=f,
                    asd=q,
                    sq=sq,
                    signal=sig,
                    unsq=unsq,
                    vacuum_err=closure,
                    min_psd=vmin,
                    solve_err=max(max(a.errors) for a in arms),
                )
            )
    finally:
        b.SRM, b.FC = old
    # Interpolate small residuals relative to a scalar *at this power* to avoid filtering artefacts.
    model = b.quantum(
        power=np.mean(pp),
        loss_ppm=np.mean([a.row["diffract"] for a in arms]),
        srm=cfg["srm"],
        fc=tuple(cfg["fc"]),
    )

    def calibrate(key, ref, db=False):
        trace = np.array([r[key] for r in raw])
        anchor = PchipInterpolator(np.log(F), ref if db else np.log(ref))(np.log(freq))
        delta = (trace if db else np.log(trace)) - anchor
        y = PchipInterpolator(np.log(freq), delta)(np.log(F))
        return ref + y if db else ref * np.exp(y)

    q = calibrate("asd", np.sqrt(model["psd"]))
    sq = calibrate("sq", model["sq_db"], True)
    signal = calibrate("signal", np.abs(model["signal"]))
    return q, sq, signal, raw


def package(a, arms, pp, res, cfg):
    prof = []
    vals = []
    rows = []
    for arm in arms:
        p, d = adjoint(arm)
        fp = fdt(a, p, res)
        dp = fdt(a, arm.profile, res)
        rows.append(dict(**arm.row, **d, cb_I=dp["cb"], cb=fp["cb"], miss=fp["miss"]))
        vals.append(fp)
        prof.append(p)
    par = combine(vals)
    q, sq, sig, raw = noise(arms, pp, res, cfg)
    ref = b.quantum()
    c = b.evaluate(**{k: par[k] for k in ["cb", "ct", "sb", "st"]}, spectra=True)[
        "components"
    ]
    c["q"] = b.REF["q"] * q / np.sqrt(ref["psd"])
    psd = sum(y**2 for y in c.values())
    y = dict(**c, psd=psd, sq=sq, signal=sig, signal_ratio=sig / abs(ref["signal"]))
    coarse = b.ranges(psd, n=192)
    summary = dict(
        **{k: par[k] for k in ("cb", "bulk", "shear", "ct", "st")},
        **coarse,
        cb_I=np.sqrt(np.mean([u["cb_I"] ** 2 for u in rows])),
        sq30=b._at(sq, 30),
        sq50=b._at(sq, 50),
        sq100=b._at(sq),
        sq1k=b._at(sq, 1000),
        q100=b._at(c["q"]),
        cb100=b._at(c["cb"]),
        signal100=b._at(y["signal_ratio"]),
        maxsolve=max(x["solve_err"] for x in raw),
        maxvac=max(abs(x["vacuum_err"]) for x in raw),
        worst_psd=min(x["min_psd"] for x in raw),
        adjcheck=max(x["adj_deriv_err"] for x in rows),
    )
    return summary, y, rows, raw, np.stack(prof)


def static(a, tag, prep, scale):
    pairs = (
        HOLDOUT
        if tag == "AB"
        else (
            (int(tag), int(tag) + 1)
            if str(tag).isnumeric()
            else tuple(tuple(j.split("+")) for j in tag.split(","))
        )
    )
    z = []
    mapping = "focus" if prep in ("focus", "z6") else "radial"
    for pair in pairs:
        e = a.maps(pair, mapping)
        if prep == "full":
            e = a.zernike(e, 3, True)
        if prep == "z6":
            correct = e - a.zernike(e, 6, True)
            pv = np.ptp(correct, axis=(1, 2), keepdims=True)
            e = e - 0.99 * correct * np.minimum(1.0, 80e-9 / np.maximum(pv, 1.0e-20))
        z.append(e * scale)
    return np.stack(z)


def centroid(a, pr):
    return np.mean(pr * (a.x - 1j * a.y).T, axis=2) @ (a.g.weight**2)


def tilt_sag(a, u):
    return 2 * np.real(u[:, None, None] * (a.x + 1j * a.y))
