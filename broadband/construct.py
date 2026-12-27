from mode import project
from time import perf_counter
from types import SimpleNamespace
from control import kb, hbar
from suite import *
from scipy.optimize import brentq

shared = common_settings("B")
sp = shared.model()


def resources(p):
    b = abs(p.b) ** 2
    inc = abs(p.inc) ** 2
    through = max(
        np.maximum(b[p.idx[l[1]]], inc[p.idx[l[1]]]).reshape(2, -1).max(axis=1).min()
        for l in p.a
        if l[0] in ("m1", "bs1")
    )
    return dict(
        peak=max(b),
        through=through,
        pump=sum(abs(p.pump) ** 2),
        pd=max(b[p.w != 0]),
        mirrors=len(p.masses),
        largest=max(p.mu),
        mass=sum(p.mu),
        energy=p.L @ b / C,
        **powers(p),
    )


caps = dict(
    peak=3.49e6, through=1995.0, pump=190.0, pd=0.020, largest=200.0, energy=190.0
)


def cap(d):
    return max(d[q] / v for q, v in caps.items())


def dc(a, peak=3.466e6, through=1981.0, mass=193.0, L=0.00955, balance=1.0, sub=False):
    # Prescribe zero at east. At this boundary there is no incoming carrier from M6 or from FI1.
    t = val(a, ("BS1", 2))
    r = amp(a, "BS1")
    r5 = amp(a, "M5")
    alpha = np.array([-r.conjugate() * r5, 1.0])
    beta = np.array([r, r * alpha[0] - t * r5])

    def incident(i, h):
        return (alpha[i] - np.sqrt(1 - h - 5e-6) * beta[i]) / (1j * np.sqrt(h))

    h4 = val(a, ("M4", 2))
    h2 = brentq(
        lambda h: abs(incident(0, h)) - balance * abs(incident(1, h4)),
        1.0e-5,
        0.08,
        xtol=1e-16,
    )
    l = np.array([incident(0, h2), incident(1, h4)])
    c = np.sqrt(1 - np.array([h2, h4]) - 5.0e-6) * l + 1j * np.sqrt([h2, h4]) * beta
    ph = np.angle(c / l) / 2
    b = np.array([val(a, (k, 2)) for k in ["M1", "M3"]])
    E = (l - c * np.sqrt(1 - b - 5e-6) * np.exp(-2j * ph)) / (1j * np.sqrt(b))
    # Gauge chosen in radians. Preserve nominal X arm phase independent of dark-state rotation.
    E *= np.exp(1j * (np.deg2rad(116.4714297263143) - np.angle(l[0])))
    scale = peak / max(abs(l) ** 2)
    f = abs(E[1]) ** 2 / (abs(E) ** 2).sum()
    angleY = np.angle(E[1], deg=True) % 360
    d = {
        ("M2", 2): h2,
        ("M1", 4): np.rad2deg(ph[0]),
        ("M3", 4): np.rad2deg(ph[1]),
        ("Pump", 2): scale * (abs(E) ** 2).sum() / 0.999995,
        ("inputBS", 2): 0.999995 * f,
        ("Pump", 4): angleY - 90.0,
        ("inputBS", 4): (np.angle(E[0], deg=True) - angleY + 90.0) / np.sqrt(2),
        ("L3", 2): L,
    }
    masses = [mass * min(1, balance**2)] * 2 + [mass * min(1, 1 / balance**2)] * 2
    d.update({("mass", k): v for k, v in zip(["M1", "M2", "M3", "M4"], masses)})
    ans = mod(a, d)
    q = resources(Net(ans))
    s = min(
        1,
        through / q["through"],
        peak / q["peak"],
        189.0 / q["energy"],
        (188.0 - L) / (q["pump"] - L),
    )
    if s < 1:
        ans = mod(ans, {("Pump", 2): val(ans, ("Pump", 2)) * s})
    return ans
