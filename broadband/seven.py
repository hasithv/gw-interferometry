from construct import *
import suite as s
import construct as red
from unittest.mock import patch
from dataclasses import replace


def initialize(a, name="joint"):
    with patch("closed.optics", return_value=a):
        return closed.calibrate.__wrapped__(name)


def build(a, e=(0.0, 0.0, 0.0), m=0.0, cal=None, g=None):
    if cal is None:
        cal = initialize(a)
    if g is None:
        g = s.common_settings("N7M")
    h, d, t = e
    par = dict(M1=h + d, M3=h - d, M8=t)
    b = s.shift(a, **{k: v for k, v in par.items() if k in {l[1] for l in a}})
    with (
        patch("closed.offset", return_value=b),
        patch("closed.calibrate", return_value=cal),
    ):
        return closed.Locked("joint", replace(g, mismatch=m), e)


def resources(p):
    d = red.resources(p)
    d["cap"] = red.cap(d)
    return d


def restore(b, h):
    r = shift(
        b, BS1=-np.sqrt(2) * h, M5=-h, M2=h, M4=h, M1=-h, M3=-h, L3=-2 * h, SQZ1=-2 * h
    )
    return [l for l in r if l[1] not in ("phaseRelay", "forward", "up")] + [
        ["s", "direct", "2", "c", "g"]
    ]


def make(
    base="N7M",
    T=15,
    BS=None,
    phi=None,
    H=None,
    T4=None,
    T7=None,
    T8=None,
    p7=None,
    p8=None,
    lo=None,
    sq=None,
    m5=None,
    mass=192,
    P=3.466e6,
    thr=1981,
):
    a = original(base)
    if H is None:
        H = val(a, ("M2", 4))
    b = align(a)
    if phi is None:
        phi = val(b, ("M5", 4))
    d = {
        ("M1", 2): T * 1e-6,
        ("M3", 2): T * 1e-6,
        ("M5", 4): phi,
        ("BS1", 4): phi * np.sqrt(2),
        ("phaseRelay", 4): H * np.sqrt(2),
    }
    for k, v in [
        (("M4", 2), T4),
        (("M7", 2), T7),
        (("M8", 2), T8),
        (("M7", 4), p7),
        (("M8", 4), p8),
        (("mass", "M5"), m5),
        (("BS1", 2), BS),
        (("L3", 4), lo),
        (("SQZ1", 4), sq),
    ]:
        if v is not None:
            d[k] = v
    return restore(dc(mod(b, d), peak=P, mass=mass, through=thr), H)


from construct import C, K, sp, HV, kb, hbar, project


def joint(p, f, local=True, details=False):
    n = p.n
    m = len(p.mu)
    groups = [{"M1": 1, "M2": 1}, {"M3": 1, "M4": 1}]
    if "M5" in p.masses:
        groups.append({"M5": 1})
    W, V = project(p, groups)
    t0 = len(groups)
    phase = np.exp((-2j * np.pi / C) * f[:, None] * p.L)
    A = p.S @ p.P
    G = (W @ p.G) @ p.P
    D = p.D @ V * p.x0
    B = W @ p.F

    # Four right hand sides per optical adjoint for each sideband
    def rows(A, G, B, d, R):
        M = np.eye(n) - A * phase[:, None, :]
        rhs = np.empty((len(f), 1 + t0, n), complex)
        rhs[:, 0] = R
        rhs[:, 1:] = B + G * phase[:, None, :]
        x = np.linalg.solve(M.transpose(0, 2, 1), rhs.transpose(0, 2, 1)).transpose(
            0, 2, 1
        )
        return x, x @ d

    a, h = rows(A, G, B, D, p.R[:n])
    b, j = rows(A.conj(), G.conj(), B.conj(), D.conj(), p.R[n : 2 * n])
    k = h + j
    g = k[:, 0]
    K0 = k[:, 1:]

    def damp(d, fc):
        return (
            d
            * 1j
            * f
            * np.exp(-2j * np.pi * f * sp.delay)
            / (1 + 1j * f / fc) ** sp.order
        )

    arm = np.array([s in ["M1", "M2", "M3", "M4"] for s in p.masses])
    if local:
        c = np.where(arm, damp(sp.am, sp.ca)[:, None], damp(sp.ax, sp.cx)[:, None])
        fr = np.where(arm, sp.fa, sp.fx)
        phi = np.where(arm, sp.phi, sp.auxPhi)
        dyn = ((fr**2 * (1 + 1j * phi) + c)[:, [0, 0, 4][:t0]] - f[:, None] ** 2) / 400
    else:
        dyn = -(f[:, None] ** 2) / 400
    z = np.linalg.solve(
        (K0 + np.eye(t0) * dyn[:, None, :]).transpose(0, 2, 1), g[:, :, None]
    )[:, :, 0]
    x = a[:, 0] - np.einsum("fi,fij->fj", z, a[:, 1:])
    y = b[:, 0] - np.einsum("fi,fij->fj", z, b[:, 1:])
    force = z @ W
    ia = x @ p.S - force @ p.G
    ib = y @ p.S.conj() - force @ p.G.conj()
    u = (
        0.5j
        * K
        * p.sign
        * p.L
        * np.exp(-1j * np.pi * f[:, None] * p.L / C)
        * np.sinc(f[:, None] * p.L / C)
    )
    H = ((ia * p.inc - ib * p.inc.conj()) * u).sum(1)
    amp = ((x * abs(p.pump)) @ p.pump + (y * abs(p.pump)) @ p.pump.conj()) * 2e-9
    freq = (x @ p.pump - y @ p.pump.conj()) * 1e-8
    q = 2 * (abs(x) ** 2 + abs(y) ** 2) * p.vac**2
    q[:, p.free] += 2 * (abs(ia[:, p.free]) ** 2 + abs(ib[:, p.free]) ** 2)
    i = next(iter(p.sq))
    db, t = p.sq[i]
    l = x[:, i] * np.exp(1j * t)
    r = y[:, i] * np.exp(-1j * t)
    anti = abs(l - r) ** 2 * 10 ** (db / 10)
    quiet = abs(l + r) ** 2 * 10 ** (-db / 10)
    q[:, i] = 0.0
    # Lump all unused input and loss ports separately from the driven pair.
    vac = q.sum(1)
    A = abs(l)
    B = abs(r)
    R = 10 ** (db / 10)
    ph = 0.5 * np.angle(r * l.conj())
    q[:, i] = anti + quiet
    unit = 1e25 / abs(H)
    data = dict(
        q=np.sqrt(0.5 * HV * q.sum(1)) * unit,
        amp=abs(amp) * unit,
        freq=abs(freq) * unit,
    )
    if local:
        w = force * p.unit * unit[:, None]
        temp = np.where(arm, sp.temp, sp.auxT)

        def norm(x):
            return np.linalg.norm(x, axis=1)

        surf = norm(
            (x @ p.D + y @ p.D.conj())
            * unit[:, None]
            * np.sqrt(4 * kb * temp * 5e-6 * sp.coat / (np.pi**2 * f[:, None] * 160e9))
            / np.where(arm, 0.09, 0.03)
        )
        s, h = p.p[p.idx["inputBS"][1:3]]
        link = (
            norm(ia[:, [s, h]] * p.inc[[s, h]] - ib[:, [s, h]] * p.inc[[s, h]].conj())
            * unit
            * K
            * sp.path
        )
        data.update(
            suspension=norm(
                w
                * np.sqrt(4 * kb * temp * p.mu * (2 * np.pi) * fr**2 * phi / f[:, None])
            ),
            sensor=norm(w * (2 * np.pi) ** 2 * p.mu * c)
            * sp.sensor
            * np.sqrt(1 + 1 / f**4),
            ba=norm(w) * hbar / sp.sensor / np.sqrt(0.8),
            act=norm(w) * sp.act,
            coat=surf,
            detector=np.sqrt(2 * HV * sum(abs(p.w * p.b) ** 2) * (1 / sp.eta - 1))
            * unit,
            path=link,
        )
    data["total"] = np.sqrt(sum(v * v for v in data.values()))
    data.update(
        H=H * np.exp(-2j * np.pi * f / C),
        loud=np.sqrt(0.5 * HV * anti) * unit,
        quiet=np.sqrt(0.5 * HV * quiet) * unit,
        f=f,
    )
    norm2 = 0.5 * HV * unit**2
    data.update(
        vac=vac * norm2,
        even=(A + B) ** 2 / R * norm2,
        odd=(A - B) ** 2 * R * norm2,
        scale=4 * (R - 1 / R) * A * B * norm2,
        angle=ph,
        tech=data["total"] ** 2 - data["q"] ** 2,
        laserQ=(q[:, p.idx["Pump"][0]] + q[:, p.idx["L3"][0]]) * norm2,
    )
    data["floor"] = data["vac"] + data["even"] + data["odd"]
    if details:
        data["clamped"] = (
            np.sqrt(0.5 * HV * 10 ** (db / 10))
            * (a[:, 0, i] * np.exp(1j * t) - b[:, 0, i] * np.exp(-1j * t))
            * unit
        )
        data["residual"] = np.sqrt(0.5 * HV * 10 ** (db / 10)) * (l - r) * unit
        data["trace"] = np.trace(K0, axis1=1, axis2=2)
    return data


def profile(a, f=F):
    return joint(s.Net(a), f)


def budgets(y, shift=0.0):
    q = y["floor"] + y["scale"] * np.sin(y["angle"] - np.deg2rad(shift)) ** 2
    return np.sqrt(q), np.sqrt(q + y["tech"])


def gm(a):
    return np.exp(np.mean(np.log(a), axis=-1))


def best(y, weight=0.5):
    # Local tangential upper bounds on log variance. Multi-start, one fixed squeeze rotation.
    a = y["floor"]
    b = y["scale"] / 2
    x = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    w = np.exp(2j * y["angle"])
    for k in range(70):
        z = a + b * (1 - (np.exp(-1j * x[:, None]) * w).real)
        u = weight / z + (1 - weight) / (z + y["tech"])
        h = np.angle(u @ (b * w))
        if abs(np.exp(1j * x) - np.exp(1j * h)).max() < 5e-10:
            break
        x = h
    z = a + b * (1 - (np.exp(-1j * h[:, None]) * w).real)
    return (
        np.rad2deg(
            h[
                np.argmin(
                    weight * np.log(z).mean(1)
                    + (1 - weight) * np.log(z + y["tech"]).mean(1)
                )
            ]
        )
        / 2
    )


def arcs(y, top):
    # top is a list of (target ASD array, tech variance to include)
    rem = np.minimum.reduce([cap**2 - extra for cap, extra in top]) - y["floor"]
    if min(rem) < -1.0e-10:
        return []
    t = np.arcsin(
        np.sqrt(np.clip(np.maximum(rem, 0) / np.maximum(y["scale"], 1e-100), 0, 1))
    )
    sets = [(-np.pi / 2, np.pi / 2)]
    for mid, w in zip(y["angle"], t):
        if w >= np.pi / 2:
            continue
        new = []
        for l, r in sets:
            for j in [-np.pi, 0, np.pi]:
                a = max(l, mid + j - w)
                b = min(r, mid + j + w)
                if a <= b:
                    new.append((a, b))
        sets = new
        if not sets:
            return []
    return [(float(np.rad2deg(l)), float(np.rad2deg(r))) for l, r in sets]


def minimax(y, q, t, mix="both"):
    lo = 0.0
    hi = 10.0

    def feasible(v):
        c = [(v * q, 0.0), (v * t, y["tech"])]
        return arcs(y, c if mix == "both" else [c[int(mix == "total")]])

    for i in range(34):
        mid = (lo + hi) / 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid
    l, r = feasible(hi)[0]
    return hi, (l + r) / 2
