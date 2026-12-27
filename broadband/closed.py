"""Closed-loop benchmark. Frequencies z=s/(2*pi) in Hz, sign convention M += drive*measurement."""

from control import *
from functools import lru_cache
from dataclasses import asdict

folder = root / "closed_loop"


@lru_cache(None)
def optics(name):
    a = inp(name)
    if name == "Voyager":
        a = [["Pump" if x == "L00_03" else x for x in l] for l in a]
    return a


def offset(name, h=0, d=0, t=0):
    m = {
        "Z": ("MB1_3_r", "MB2_2_d", "MB3_3_u"),
        "Voyager": ("M07_03", "M02_06", "M06_01"),
    }.get(name, ("M1", "M3", "M8"))
    return shift(
        optics(name),
        **{
            k: v
            for k, v in zip(m, [h + d, h - d, t])
            if k in {l[1] for l in optics(name)}
        },
    )


offsets = [(0.0, 0.0, 0.0), (-1e-6, 0.0, 0.0), (1e-6, 0.0, 0.0)] + [
    (i * 1e-6, j * 1e-8, k * 1e-4) for i in [-1, 1] for j in [-1, 1] for k in [-1, 1]
]


@dataclass(frozen=True)
class Gains:
    b: float = 220.0
    tilt: float = 0.0
    diff: float = 0.0
    center: float = 19.4
    width: float = 5.0
    band_order: int = 1
    mix: float = 0.12
    delay: float = 50.0e-6
    fa: float = 0.45
    fx: float = 1.65
    ax: float = 0.035
    cx: float = 5.9
    am: float = 0.013
    ca: float = 1.55
    cg: float = 1.0
    dg: float = 1.0
    plateau: float = 0.0
    zero: float = 2.5
    mismatch: float = 0.0

    def model(self):
        return replace(
            common(self.b, lag=self.delay),
            fa=self.fa,
            fx=self.fx,
            cx=self.cx,
            ax=self.ax,
            am=self.am,
            ca=self.ca,
        )


def initial(name):
    if name == "Z":
        return Gains(b=350.0, tilt=0.001504, diff=1.5, fx=4.5, cx=16.0, ax=0.12)
    if name == "Voyager":
        return Gains(b=220.0, fa=1.1, am=0.07, ca=4.0)
    return Gains()


@lru_cache(None)
def calibrate(name):
    a = optics(name)
    L = Loop(a, common())
    p = L.p
    n = L.n
    orient = np.array([-1 if x in ("M02_05", "M03_03") else 1 for x in p.masses])
    cv = L.vec * orient
    r = L.obs * L.dc

    def gain(f):
        M = p.matrix(2j * np.pi * f)
        return -r @ splu(M[:n, :n]).solve(M[:n, n:] @ cv)

    return (
        float(gain(0).real),
        float(-gain(1).real / gain(1).imag),
        cv,
        r / gain(0).real,
    )


class Locked(Loop):
    def __init__(self, name, g, err=(0, 0, 0)):
        self.name = name
        self.g = g
        self.err = err
        a = offset(name, *err)
        super().__init__(a, g.model())
        p = self.p
        n = self.n
        self.dc, self.fp, self.vec, self.obs = calibrate(name)
        self.dv = self.vec * self.sign
        self.cmd = np.stack((self.vec, self.dv), axis=1)
        # Difference and sum of the same two detected powers. No new optical readout.
        self.sumrow = p.R[:n] * (np.tile(p.w, 2) - g.mix) / p.x0
        self.W = np.stack([self.obs, self.sumrow])
        self.senseidx = p.idx["Pump"][0] if "Pump" in p.idx else p.idx["L_1_0"][0]
        self.imp = np.hypot(
            np.sqrt(HV * 0.5 * (1 / self.sp.etaR - 1)),
            self.sp.refphase * abs(p.inc[self.senseidx]),
        ) / abs(self.dc)

    def gains(self, z):
        g = self.g
        b = g.b
        h = (2 * g.width * z / (z * z + 2 * g.width * z + g.center**2)) ** g.band_order
        u = (
            (b * b + 1.35 * b * z)
            * (1 + z / self.fp)
            / (1 + z / (9 * b)) ** 2
            * np.exp(-2 * np.pi * z * g.delay)
            * g.cg
        )
        v = g.diff * 1e-5 * h * np.exp(-2 * np.pi * z * (g.delay + 1 / C)) * g.dg
        if g.plateau:
            u *= ((z + g.zero) / (z + g.zero * b / g.plateau)) ** 2
        return np.array([[1.0, g.mismatch], [g.mismatch, 1.0]]) @ np.array(
            [[u, 0.0], [g.tilt * u, v]]
        )

    def matrix(self, z, band=False):
        p = self.p
        n = self.n
        M = p.matrix(2 * np.pi * z).toarray()
        thermal = 1j * self.D * self.phi if band else np.diag(z * self.visc)
        M[n:, n:] += (self.D + thermal + self.C(z)) / 400
        M[n:, :n] += self.cmd @ self.gains(z) @ self.W / 400
        return M

    def reduced(self, z):
        # Eliminate the optical coordinates alone. Evaluate a normalized determinant.
        n = self.n
        M = self.p.matrix(2 * np.pi * z)
        V = splu(M[:n, :n]).solve(M[:n, n:].toarray())
        diag = self.fr**2 + z * z + z * self.visc + np.diag(self.C(z))
        D = np.diag(diag) - 400 * M[n:, :n] @ V
        R = -self.W @ V
        return diag, D, R

    def scalar(self, z):
        diag, D, R = self.reduced(z)
        D += self.cmd @ self.gains(z) @ R
        lu, perm = la.lu_factor(D / diag[:, None], check_finite=False)
        v = np.diag(lu)
        assert (abs(v) > 0).all() and np.isfinite(v).all()
        return np.prod(v / abs(v)) * (-1) ** int(sum(perm != np.arange(self.m)))

    def responses(self, f):
        # Open auxiliary loops here, retain local damping. M is reused in Net.
        p = self.p
        z = 1j * f
        n = self.n
        c = self.C(z)
        M = p.matrix(2 * np.pi * z)
        M.data[p.mm[2] != 0] += (self.fr**2 * (1 + 1j * self.phi) + np.diag(c)) / 400
        lu = splu(M)
        reads = np.zeros((3, p.size), complex)
        reads[0] = p.R
        reads[1:, :n] = self.W * p.x0
        H = lu.solve(reads.T, "T").T
        P = H[:, n:] @ self.cmd / (400 * p.x0)
        G = self.gains(z)
        # Science = y0 - P0 G (I + Paux G)^-1 yaux. Includes in-loop sensing noise.
        u = np.linalg.solve((np.eye(2) + P[1:] @ G).T, P[0] @ G)
        return H, u, c, P

    def spectrum(self, fs, comp=None):
        # comp holds nominal command-to-output transfer rows in common and differential basis.
        p = self.p
        n = self.n
        sp = self.sp
        rows = []
        channels = "f H q amp freq suspension sensor ba act coat detector ref path total".split()
        for j, f in enumerate(fs):
            z = 1j * f
            H, u, c, P = self.responses(f)
            if comp is not None:
                # Recorded commands may be subtracted offline at each Fourier bin.
                # Coefficients fixed from the nominal model, never re-fit at offsets.
                G = self.gains(z)
                # Only the commanded forces are available. Real arm gain errors are unknown.
                T = np.array([[1.0, self.g.mismatch], [self.g.mismatch, 1.0]])
                u = np.linalg.solve(
                    (np.eye(2) + P[1:] @ G).T,
                    (P[0] - np.linalg.solve(T.T, comp[j])) @ G,
                )
            r = (H[0] - u @ H[1:]) * np.exp(-2j * np.pi * f / C)
            d = p.detection(f, r, True)
            h = d["h"]
            unit = 1e25 / abs(h)
            w = d["z"] * p.unit * unit
            g = w @ ((2 * np.pi) ** 2 * p.mu[:, None] * c)
            q = np.sqrt(HV * 0.5 * sum(d["q"])) * unit
            thermal = la.norm(
                w
                * np.sqrt(
                    4 * kb * self.temp * p.mu * (2 * np.pi) * self.fr**2 * self.phi / f
                )
            )
            sense = la.norm(g) * sp.sensor * np.sqrt(1 + 1 / f**4)
            ba = la.norm(w) * hbar / sp.sensor / np.sqrt(0.8)
            actuator = la.norm(w) * sp.act
            surf = -(r[:n] @ p.M0[:n, n:]) / p.x0 * unit
            coat = la.norm(
                surf
                * np.sqrt(4 * kb * self.temp * 5e-6 * sp.coat / (np.pi**2 * f * 160e9))
                / np.where(self.arm, 0.09, 0.03)
            )
            # One efficiency vacuum per diode, shared by both readouts.
            eff = p.w - u[1] * (abs(p.w) - self.g.mix * p.w)
            det = np.sqrt(2 * HV * sum(abs(eff * p.b) ** 2) * (1 / sp.eta - 1)) * unit
            ref = abs(u[0]) * self.imp * unit
            link = 0.0
            if "inputBS" in p.idx:
                k = p.idx["inputBS"][1:3]
                link = (
                    la.norm(
                        d["ia"][p.p[k]] * p.inc[p.p[k]]
                        - d["ib"][p.p[k]] * p.inc[p.p[k]].conj()
                    )
                    * unit
                    * K
                )
            parts = [
                q,
                abs(d["amp"]) * unit,
                abs(d["fr"]) * unit,
                thermal,
                sense,
                ba,
                actuator,
                coat,
                det,
                ref,
                link * sp.path,
            ]
            rows.append([f, h, *parts, la.norm(parts)])
        return {
            k: (v if k == "H" else v.real) for k, v in zip(channels, np.array(rows).T)
        }

    def paths(self, fs):
        return np.stack([self.responses(f)[3][0] for f in fs])


def winding(L, density=1, save_path=None, extend=50000.0):
    d = density
    f = np.unique(
        np.r_[
            0.0,
            np.geomspace(1e-6, extend, 1100 * d),
            np.linspace(0.3, 1.3, 120 * d),
            np.linspace(1.4, 1.95, 85 * d),
            np.linspace(2.0, 7.0, 201 * d),
            np.linspace(13, 32, 200 * d),
            *[np.linspace(x - 0.14, x + 0.14, 45 * d) for x in np.unique(L.fr)],
        ]
    )
    vals = {x: L.scalar(1j * x) for x in f}
    for i in range(25):
        f = np.array(sorted(vals))
        v = np.array([vals[x] for x in f])
        step = abs(np.angle(v[1:] / v[:-1]))
        kk = np.flatnonzero(step > 0.17)
        if not len(kk):
            break
        for k in kk:
            x = (f[k] + f[k + 1]) / 2
            vals[x] = L.scalar(1j * x)
    ph = np.unwrap(np.angle(v))
    assert step.max() < 0.18
    # Reference stability, separately for each active suspension type
    z = 1j * f
    for arm in (False, True):
        s = L.sp
        fr, a, c = (s.fa, s.am, s.ca) if arm else (s.fx, s.ax, s.cx)
        D = (
            fr**2
            + z * z
            + z * fr * (s.phi if arm else s.auxPhi)
            + a * z * np.exp(-2 * np.pi * z * s.delay) / (1 + z / c) ** s.order
        )
        h = np.unwrap(np.angle(D / (fr**2 + z * z + 0.03 * z)))
        assert abs(h[-1]) < 1e-3 and max(abs(np.diff(h))) < 2.75
    if save_path is not None:
        np.savez_compressed(save_path, f=f, sign=v)
    return (ph[0] - ph[-1]) / np.pi, float(step.max()), int(len(f))
