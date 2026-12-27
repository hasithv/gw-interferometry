from base import *
import scipy.linalg as la


def core(a):
    return (
        ["M1", "M2", "M3", "M4"]
        if any(x[1] == "M1" for x in a)
        else (
            ["M03_03", "M07_03", "M02_05", "M02_06"]
            if any(x[1] == "M03_03" for x in a)
            else arms
        )
    )


from dataclasses import dataclass, replace

kb = 1.380649e-23
hbar = 1.054571817e-34
dest = out / "ctrl"
dest.mkdir(exist_ok=True)


@dataclass
class Spec:
    fa: float = 0.65
    fx: float = 1.2
    am: float = 0.03
    ax: float = 0.04
    order: int = 3
    ca: float = 2.5
    cx: float = 4.0
    delay: float = 0.00025
    sensor: float = 3e-16
    act: float = 1e-16
    temp: float = 10.0
    phi: float = 1e-10
    auxT: float = 300.0
    auxPhi: float = 1e-8
    coat: float = 1e-5
    eta: float = 0.99
    reflection: bool = False
    bw: float = 40.0
    lag: float = 0.00005
    refphase: float = 1e-8
    mismatch: float = 0.0
    etaR: float = 0.8
    path: float = 0.0
    scale: float = 1.0


class Loop:
    def __init__(self, a, sp=Spec()):
        self.p = p = Net(a)
        self.n = 2 * p.n
        self.m = len(p.mu)
        self.sp = sp
        self.I = np.eye(self.m)
        self.arm = u = np.array([k in core(a) for k in p.masses])
        self.fr = np.where(u, sp.fa, sp.fx)
        self.phi = np.where(u, sp.phi, sp.auxPhi)
        self.temp = np.where(u, sp.temp, sp.auxT)
        self.D = np.diag(self.fr**2)
        self.visc = self.fr * self.phi
        self.ctrl = []
        for mask, d, c in [(u, sp.am, sp.ca), (~u, sp.ax, sp.cx)]:
            if d:
                self.ctrl.append(
                    (
                        np.diag(mask * d) * sp.scale,
                        np.array([1.0, 0.0]),
                        np.poly([-c] * sp.order) / c**sp.order,
                    )
                )
        self.vec = u * 0.5
        self.obs = np.zeros(self.n, complex)
        self.imp = 0.0
        self.sign = np.array(
            [1 if k in core(a)[:2] else -1 if k in core(a)[2:] else 0 for k in p.masses]
        )
        if sp.reflection:
            k = p.idx[next(key for key in ("Pump", "L1", "L_1_0") if key in p.idx)][0]
            h = p.p[k]
            self.obs[h] = np.exp(-1j * np.angle(p.inc[k])) / (2j * p.x0)
            self.obs[h + p.n] = self.obs[h].conjugate()

            def gain(f):
                M = p.matrix(2j * np.pi * f)
                return -self.obs @ splu(M[: self.n, : self.n]).solve(
                    M[: self.n, self.n :] @ self.vec
                )

            self.dc = gain(0).real
            self.fp = -gain(1).real / gain(1).imag
            self.obs /= self.dc
            self.imp = np.hypot(
                np.sqrt(HV * 0.5 * (1 / sp.etaR - 1)), sp.refphase * abs(p.inc[k])
            ) / abs(self.dc)

    def C(self, z):
        return sum(
            (r * (np.polyval(b, z) / np.polyval(d, z)) for r, b, d in self.ctrl),
            np.zeros_like(self.D),
        ) * np.exp(-2 * np.pi * z * self.sp.delay)


def watts(a):
    p = Net(a)
    b = abs(p.b) ** 2
    inc = abs(p.inc) ** 2
    through = max(
        np.maximum(b[p.idx[l[1]]], inc[p.idx[l[1]]]).reshape(2, -1).max(axis=1).min()
        for l in a
        if l[0] in ("m1", "bs1")
    )
    return dict(
        peak=max(b),
        through=through,
        pump=sum(abs(p.pump) ** 2),
        pd=max(b[p.w != 0]),
        mirrors=len(p.masses),
    )


def common(b=40, **x):
    return Spec(
        fa=0.45,
        am=0.013,
        ca=1.55,
        fx=1.65,
        ax=0.035,
        cx=5.9,
        path=x.pop("path", 1e-17),
        reflection=True,
        bw=b,
        **x,
    )
