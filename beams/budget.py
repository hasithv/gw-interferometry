"""A# budget and source-frame IMR ranges. Units SI, Hz, ASD per sqrt(Hz), Mpc."""

from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.integrate import cumulative_trapezoid

with np.load(Path(__file__).with_name("reference.npz")) as _npz:
    REF = {k: _npz[k] for k in _npz.files}
F = REF["f"]
C = 299792458.0
L = 3994.5
WAVELENGTH = 1064e-9
K0 = 2 * np.pi / WAVELENGTH
MASS = 105.0
VAC2 = (
    1.054571817e-34 * K0 * C / 2
)  # single-sided power quadrature vacuum variance (W/Hz)
TITM = 0.014
LSEC = 55.0
P0 = 1.5e6
SQDB = 18.0
ARM0 = 75.0
SEC0 = 500.0
FC0 = 30.0
TIN = 0.96
TOUT = 0.965
SIGMA = 0.010
SRM = 0.325


def _coerce(x):
    return np.broadcast_to(np.asarray(x(F) if callable(x) else x, dtype=float), F.shape)


@lru_cache(None)
def _weight(name, n=192):
    """Quadrature weights for source rate per unit comoving volume per source time."""
    zmax = {"bns": 0.85, "bbh": 8.0}[name]
    dz = zmax / n
    z = (np.arange(n) + 0.5) * dz
    zfine = np.linspace(0, zmax, 16385)

    def dr(z):
        return C / 1e3 / 67.9 / np.sqrt(0.3065 * (1 + z) ** 3 + 0.6935)

    Dc = np.interp(z, zfine, cumulative_trapezoid(dr(zfine), zfine, initial=0.0))
    freq, h = REF[name]
    # h(f,z)=(1+z)^2 h0(f*(1+z),1 Mpc)/D_L[Mpc].
    h = np.interp((1 + z[:, None]) * F, freq, h, right=0.0) * ((1 + z) / Dc)[:, None]
    # Trapezoidal d f with half-width endpoints
    df = np.gradient(F)
    df[[0, -1]] *= 0.5
    return 4 * df * h**2, 3 * Dc**2 * dr(z) * dz / (1 + z)


def ranges(psd, n=192):
    """Input one-sided strain PSD on F. Return BNS and BBH ranges in Mpc."""
    ip = 1.0 / np.asarray(psd)
    if ip.shape != F.shape or np.any(ip <= 0.0) or not np.isfinite(ip).all():
        raise ValueError("positive finite PSD on budget.F required")
    w = REF["orient"]
    ans = {}
    for name in ["bns", "bbh"]:
        a, b = _weight(name, n)
        rho = np.sqrt(np.einsum("ij,j->i", a, ip))
        if rho[-1] > 8:
            raise ValueError("Increase integration redshift limit")
        p = np.interp(8.0 / rho, w, np.linspace(1.0, 0.0, len(w)))
        ans[name] = float(np.cbrt(p @ b))
    return ans


def transfers(f, power=P0, loss_ppm=0.0, srm=SRM, sec_ppm=SEC0):
    """Differential port, tuned resonant-sideband extraction, one optical mode.
    Each input is a unit X,Y vacuum pair. Return phase row for each, and GW field in sqrt(W).
    """
    if not (
        0 < power and 0 <= loss_ppm + ARM0 < 1e6 and 0 <= sec_ppm < 1e6 and 0 < srm <= 1
    ):
        raise ValueError("Nonphysical arm or recycling parameters")
    om = 2 * np.pi * f
    r, t = np.sqrt(1 - TITM), np.sqrt(TITM)
    rs, ts = np.sqrt(1 - srm), np.sqrt(srm)
    los = (ARM0 + loss_ppm) * 1e-6
    ls = sec_ppm * 1e-6
    D = np.exp(-1j * om * L / C)
    E = np.exp(-1j * om * LSEC / C)
    Z = E * np.sqrt(1 - ls)
    b = np.sqrt(1 - los) * D**2
    shear = -b * 16 * K0 * power / (MASS * C * om**2)
    den = 1 - r * b
    # Matrices are [[d,0],[s,d]]. Subscript x is lower-left element s.
    R = (b - r) / den
    Rx = TITM * shear / den**2
    A = t / den
    Ax = t * r * shear / den**2
    H = E * Z * R
    Hx = E * Z * Rx
    g = 1 + rs * H
    B = ts / g
    Bx = -ts * rs * Hx / g**2
    dark = (srm * Hx / g**2, (rs + H) / g)
    sec = (Bx * np.sqrt(ls), B * np.sqrt(ls))
    arm = (Z * (B * Ax + Bx * A) * np.sqrt(los), Z * B * A * np.sqrt(los))
    h = (
        Z
        * B
        * A
        * (2 * K0 * np.sqrt(power * (1 - los)) * D * L / np.sqrt(2))
        * np.sinc(2 * f * L / C)
    )
    return dark, arm, sec, h


def filter_pair(f, gamma, delta, fc_ppm=FC0):
    """Upper and conjugate lower FC reflectivities. gamma is input-coupler HWHM in Hz."""
    tau = 2 * 300.0 / C
    if not (0 < gamma < 1 / (4 * np.pi * tau) and 0 <= fc_ppm < 1e6):
        raise ValueError("Filter linewidth or loss outside physical domain")
    r = np.sqrt(1 - 4 * np.pi * tau * gamma)

    def side(d):
        z = np.sqrt(1 - 1e-6 * fc_ppm) * np.exp(-2j * np.pi * tau * (f - d))
        return (z - r) / (1 - r * z)

    a, b = side(delta), side(-delta)
    return (a + b) / 2, (a - b) / (2j)


def squeeze(sq_db=SQDB, jitter=SIGMA):
    """Diagonal variances averaged over Gaussian fluctuations of squeeze angle."""
    a = 10 ** (sq_db / 10)
    v = (1 - np.exp(-2 * jitter * jitter)) / 2
    return a * (1 - v) + v / a, (1 - v) / a + a * v


def _norm(x):
    return abs(x[0]) ** 2 + abs(x[1]) ** 2


# Fixed FC settings for all nominal-power configurations.
FC = (39.782714, 40.077945)


@lru_cache(maxsize=32)
def quantum(
    power=P0,
    loss_ppm=0.0,
    mismatch=0.0,
    jitter=SIGMA,
    sq_db=SQDB,
    fc=FC,
    srm=SRM,
    inj_extra=0.0,
    sec_ppm=SEC0,
    fc_ppm=FC0,
):
    """Output mismatch means extra *power* rejected at detection. Injection is separate."""
    if not (0 <= mismatch < 1.0 and 0 <= inj_extra < 1.0):
        raise ValueError("Mismatch must be a fractional loss")
    d, a, s, h = transfers(F, power, loss_ppm, srm, sec_ppm)
    u, v = filter_pair(F, *fc, fc_ppm)
    x, y = d[0] * u + d[1] * v, d[1] * u - d[0] * v
    va, vs = squeeze(sq_db, jitter)
    ti = TIN * (1 - inj_extra)
    to = TOUT * (1 - mismatch)
    ports = {
        "anti": to * ti * va * abs(x) ** 2,
        "squeezed": to * ti * vs * abs(y) ** 2,
        "fc": to * ti * np.maximum(0.0, _norm(d) - abs(x) ** 2 - abs(y) ** 2),
        "injection": to * (1 - ti) * _norm(d),
        "sec": to * _norm(s),
        "arm": to * _norm(a),
        "readout": np.full_like(F, 1 - to),
    }
    N = sum(ports.values())
    N0 = to * (_norm(a) + _norm(s) + _norm(d)) + 1 - to
    signal = np.sqrt(to) * h
    return dict(
        psd=VAC2 * N / abs(signal) ** 2,
        sq_db=10 * np.log10(N0 / N),
        signal=signal,
        ports=ports,
    )


def _at(a, f=100.0):
    return float(np.interp(f, F, a))


def _summarize(components, q, signal, control, spectra):
    components = dict(components, control=_coerce(control))
    psd = sum(x * x for x in components.values())
    asd = np.sqrt(psd)
    rel = signal / quantum()["signal"]
    ret = dict(
        **ranges(psd),
        sq_db=_at(q, 1000.0),
        sq100=_at(q),
        sq30=_at(q, 30.0),
        signal100=_at(abs(rel)),
        asd100=_at(asd),
        q100=_at(components["q"]),
        cb100=_at(components["cb"]),
        ct100=_at(components["ct"]),
        sb100=_at(components["sb"]),
        st100=_at(components["st"]),
    )
    if spectra:
        ret.update(
            f=F,
            asd=asd,
            psd=psd,
            components=components,
            squeeze_db=q,
            signal=signal,
            signal_ratio=rel,
        )
    return ret


def evaluate(
    cb=1.0,
    ct=1.0,
    sb=1.0,
    st=1.0,
    loss_ppm=0.0,
    mismatch=0.0,
    power=P0,
    control=0.0,
    spectra=False,
    jitter=SIGMA,
    sq_db=SQDB,
    fc=FC,
    srm=SRM,
    inj_extra=0.0,
    sec_ppm=SEC0,
    fc_ppm=FC0,
    gas=1.0,
):
    """A# screen. cb,ct,sb,st,gas are ASD multipliers (scalar, array, or f->array).
    loss_ppm adds round-trip arm loss. control is an additional strain ASD.
    """
    q = quantum(
        power,
        loss_ppm,
        mismatch,
        jitter,
        sq_db,
        tuple(fc),
        srm,
        inj_extra,
        sec_ppm,
        fc_ppm,
    )
    mult = {
        "cb": cb,
        "ct": ct,
        "sb": sb,
        "st": st,
        "gas": gas,
        "seis": 1.0,
        "nn": 1.0,
        "sus": 1.0,
    }
    components = {k: REF[k] * _coerce(v) for k, v in mult.items()}
    components["q"] = REF["q"] * np.sqrt(q["psd"] / quantum()["psd"])
    return _summarize(components, q["sq_db"], q["signal"], control, spectra)


# GWINC partitions at 100 Hz, power spectra.
WI, WE = 0.053032105123166855, 0.06200672248001256
ITM = {"cb": 0.320578, "ct": 0.035171, "sb": 0.558902, "st": 0.614913}
SI, SE = 0.30713108, 0.28465827


def substrate(subI, subE, surfI, surfE):
    """Relative ASD versus frequency from per-optic surface and bulk *PSD* ratios."""
    a, b = ITM["sb"], 1.0 - ITM["sb"]
    bulk = (F / 100.0) ** 0.77
    return np.sqrt(
        (
            bulk * (a * (1 - SI) * subI + b * (1 - SE) * subE)
            + a * SI * surfI
            + b * SE * surfE
        )
        / (bulk * (a * (1 - SI) + b * (1 - SE)) + a * SI + b * SE)
    )


def combine(I, E):
    """Use finite.evaluate dictionaries for ITM and ETM, normalized at WI and WE."""

    def mix(k, x, y):
        return float(np.sqrt(ITM[k] * x + (1.0 - ITM[k]) * y))

    return dict(
        cb=mix("cb", I.get("coat_I", I["coat"]), E.get("coat_E", E["coat"])),
        ct=mix("ct", I.get("to_I", I["to"]), E.get("to_E", E["to"])),
        sb=substrate(
            I["sub"], E["sub"], I.get("subsurf", I["thin"]), E.get("subsurf", E["thin"])
        ),
        st=mix("st", I["ste"], E["ste"]),
    )
