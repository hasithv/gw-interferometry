"""Finite free cylinder. SI everywhere."""

from functools import lru_cache
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import eval_jacobi, roots_legendre
from scipy.linalg import cho_factor, cho_solve, eigh

YS = 72.0e9
NU = 0.17
ALPHA = 5.1e-7
CS = 2200 * 746.0
KAPPA = 1.38
DNDT = 8.6e-6
WAVE = 1064.0e-9
# Y/YS, Poisson ratio, n, expansion, volumetric C, dn/dT, relative loss
STACK = (
    (1.0, NU, 1.45, ALPHA, CS, DNDT, 1.0),
    (140.0 / 72.0, 0.23, 2.06, 3.6e-6, 2.1e6, 14.0e-6, 5.0),
)


def lame(y, nu):
    mu = y / (2 * (1 + nu))
    return 2 * nu * mu / (1 - 2 * nu), mu


def radial(r, R, ell, nr):
    """Mean-area orthonormal Jacobi polynomials regular at axis."""
    x = r[:, None] / R
    n = np.arange(nr)[None, :]
    a = 2 * x * x - 1
    s = np.sqrt(2 * n + ell + 1)
    b = s * eval_jacobi(n, 0, ell, a)
    d = s * eval_jacobi(np.maximum(n - 1, 0), 1, ell + 1, a) * (n + ell + 1) * 2 * x
    d[:, 0] = 0
    return x**ell * b, (x**ell * d + ell * x ** max(0, ell - 1) * b) / R


def gram(a, b, w):
    return a.T @ (w[:, None] * b)


def quad(n):
    t, w = roots_legendre(n)
    return 0.5 + 0.5 * t, 0.5 * w


def quadratic(c, M):
    return float(np.vdot(c, M @ c).real)


def coat_mats(ee, tt, gt, p, w, stack=STACK):
    """Traction on top, in-plane strains matched to substrate. Returns energies."""
    tr = ee + tt
    v = 2 * (gram(ee, ee, w) + gram(tt, tt, w)) + gram(gt, gt, w)
    t2 = gram(tr, tr, w)
    p2 = gram(p, p, w)
    la, mu = lame(1, NU)
    ts = (2 * mu * tr - p) / (la + 2 * mu)
    floor = 0
    full = 0
    to = 0
    beta = []
    for y, nu, n, a, C, b, phi in stack:
        la, mu = lame(y, nu)
        den = la + 2 * mu
        tc = (2 * mu * tr - p) / den
        d = 19 * WAVE / (4 * n)
        full = full + d * phi * (p2 / den + 2 * mu * la / den * t2 + mu * v)
        floor += d * phi / den
        to = to + d * (-a * y / (1 - 2 * nu) * tc + ALPHA / (1 - 2 * NU) * C / CS * ts)
        beta.append(b + n * a * (1 + NU) / (1 - nu) * (1 + nu + (1 - 2 * NU) * y))
    nl, nh = stack[0][2], stack[1][2]
    # Quarter-wave stack with low-index half-wave cap, thick-stack TR estimate.
    beff = (beta[1] + beta[0] * (2 * (nh / nl) ** 2 - 1)) / (4 * (nh**2 - nl**2))
    to = to - WAVE * beff * p
    return full, gram(to, to, w), floor


def half_constants(stack=STACK):
    p = np.ones((1, 1))
    cb, to, floor = coat_mats(
        -(1 + NU) * (1 - 2 * NU) * p, 0 * p, 0 * p, p, np.ones(1), stack
    )
    return cb.item(), to.item(), floor


@lru_cache(maxsize=128)
def stack_weights(optic="E", f=100.0, nu=NU, Y=YS):
    """GWINC Aplus multilayers. Vector coefficients multiply p²,t²,V,t*p.
    t = in-plane trace, V = 2 e_rr² + 2 e_tt² + gamma_rt² (strains scaled by Y).
    """
    # Geometric layer optical thickness in vacuum wavelengths, from GWINC Aplus
    dopt = dict(
        I=[0.5] + [0.192, 0.308] * 7 + [0.12320734],
        E=[0.5] + [0.23, 0.27] * 18 + [0.05882577],
    )[optic]
    high = np.arange(len(dopt)) % 2

    def pair(low, hi):
        return np.where(high, hi, low)

    n = pair(1.45, 2.09)
    d = WAVE * np.array(dopt) / n
    # Recurse from substrate to air. Differentiate the reflected phase vs all
    # one-way layer phases, including multiple internal reflection.
    rho = (n[-1] - 1.45) / (n[-1] + 1.45)
    deriv = np.zeros(len(d), complex)
    for j in range(len(d) - 1, -1, -1):
        nl = n[j - 1] if j else 1.0
        a = (nl - n[j]) / (nl + n[j])
        z = np.exp(4j * np.pi * dopt[j])
        deriv[j] += 2j * rho
        deriv *= (1 - a * a) * z / (1 + a * z * rho) ** 2
        rho = (a + z * rho) / (1 + a * z * rho)
    w = 0.5 * (deriv / rho).imag
    eta = 1 - n * w
    y = pair(70e9, 120e9) / Y
    sig = pair(0.19, 0.29)
    phi = pair(1.25e-5, 9.0e-5 * (f / 100) ** 0.1)
    la, mu = lame(y, sig)
    den = la + 2 * mu
    weights = d * phi
    energy = np.array([eta**2 / den, 2 * mu * la / den, mu, 0.0 * mu]) @ weights
    bulk = np.array([eta**2, 4 * mu**2, 0.0 * mu, -4 * eta * mu]) @ (
        weights * (la + 2 * mu / 3) / den**2
    )
    # Coating thermo-optic response with Evans et al. finite depth factor.
    C = pair(1641200.0, 2100000.0)
    kap = pair(1.38, 33.0)
    a = pair(0.51e-6, 3.6e-6)
    b = pair(8.0e-6, 14.0e-6)
    asub = 3.9e-7
    cs = 2200 * 739.0
    exp_p = d @ (a * (1 + sig) / (1 - sig) - asub * C / cs * (1 + nu) / (1 - nu))
    exp_t = d @ (-a * y / (1 - sig) + asub * C / cs / (1 - nu))
    ref_p = -d @ (w * (b + n * a * (1 + sig) / (1 - sig)))
    cc = d @ C / d.sum()
    kc = d.sum() / np.sum(d / kap)
    u = np.sqrt(cc * kc / (cs * KAPPA))
    x = d.sum() * np.sqrt(4 * np.pi * f * cc / kc)
    sn, cs_, sh, ch = np.sin(x), np.cos(x), np.sinh(x), np.cosh(x)
    g0 = 2 * (sh - sn + u * (ch - cs_))
    g1 = x * 8 * np.sin(x / 2) * (u * np.cosh(x / 2) + np.sinh(x / 2))
    g2 = x * x * ((1 + u * u) * sh + (1 - u * u) * sn + 2 * u * ch)
    den = u * x * x * ((1 + u * u) * ch + (1 - u * u) * cs_ + 2 * u * sh)
    thermo = (
        np.array(
            [
                g0 * exp_p**2 + g1 * exp_p * ref_p + g2 * ref_p**2,
                g0 * exp_t**2,
                0.0,
                (2 * g0 * exp_p + g1 * ref_p) * exp_t,
            ]
        )
        / den
    )
    ls, ms = lame(1.0, nu)
    surf = np.array([1 / (ls + 2 * ms), 2 * ms * ls / (ls + 2 * ms), ms, 0.0])
    return {
        "coat": energy,
        "bulk": bulk,
        "shear": energy - bulk,
        "to": thermo,
        "subsurf": surf,
        "transmission": 1 - abs(rho) ** 2,
        "dTR": ref_p,
        "aP": exp_p,
        "aT": exp_t,
    }


def extra_mats(ee, tt, gt, p, w):
    t = ee + tt
    v = 2 * (gram(ee, ee, w) + gram(tt, tt, w)) + gram(gt, gt, w)
    tp = gram(t, p, w)
    return dict(a0=gram(p, p, w), a1=gram(t, t, w), a2=v, a3=0.5 * (tp + tp.T))


def half_vector(nu=NU):
    c = (1 + nu) * (1 - 2 * nu)
    return np.array([1.0, c * c, 2 * c * c, -c])


def stack_psds(raw, f=100.0):
    """Unnormalized power factors, independent of α in static deformation."""
    a = np.array([raw[k] for k in ("a0", "a1", "a2", "a3")])
    result = {}
    for optic in "IE":
        w = stack_weights(optic, f)
        for key in ("coat", "to", "bulk", "shear"):
            result[key + "_" + optic] = w[key] @ a
    result["subsurf"] = w["subsurf"] @ a
    return result


def _stiffness(m, R, H, nr, nz):
    """Dimensionless Young modulus. Basis has mass Gram rho*volume*I."""
    A = np.pi * R**2
    V = A * H
    # More than exact quadrature for products of Jacobi polynomials.
    x, wx = quad(2 * nr + m + 5)
    r = R * x
    wr = 2 * A * x * wx
    z, wz = quad(nz + 2)
    wz *= H
    k = np.arange(nz)[None, :]
    Z = eval_jacobi(k, 0, 0, 2 * z[:, None] - 1) * np.sqrt(2 * k + 1)
    D = (
        eval_jacobi(np.maximum(k - 1, 0), 1, 1, 2 * z[:, None] - 1)
        * np.sqrt(2 * k + 1)
        * (k + 1)
        / H
    )
    D[:, 0] = 0
    z0 = np.sqrt(2 * k + 1) * (-1.0) ** k
    zh = np.sqrt(2 * k + 1)
    eye = np.eye(nr)
    surf = np.kron(eye, z0)
    B, Bd = radial(r, R, m, nr)
    bx = m * B / r[:, None]
    # Each component uses one radial basis and one depth basis.
    # m>0: U=(a+b)/sqrt(2), V=(b-a)/sqrt(2), u_theta=iV.
    # m=0: only U.  Independent (orthogonal) torsion is unforced.
    parts = (
        [(1, 1.0, 0.0)]
        if not m
        else [(m + 1, 2**-0.5, -(2**-0.5)), (m - 1, 2**-0.5, 2**-0.5)]
    )
    channels = []
    zero = B * 0.0
    for ell, s, t in parts:
        a, b = radial(r, R, ell, nr)
        ar = a / r[:, None]
        channels.append(
            (
                (s * b, Z),
                ((s - m * t) * ar, Z),
                (zero, Z),
                (t * b + (m * s - t) * ar, Z),
                (s * a, D),
                (t * a, D),
                (s * b + (s - m * t) * ar, Z),
            )
        )
    channels.append(((zero, Z), (zero, Z), (B, D), (zero, Z), (Bd, Z), (bx, Z), (B, D)))
    la, mu = lame(1, NU)
    coeff = [2 * mu] * 3 + [mu] * 3 + [la]
    K = np.block(
        [
            [
                sum(
                    c * np.kron(gram(a, b, wr), gram(j, l, wz))
                    for c, (a, j), (b, l) in zip(coeff, ci, cj)
                )
                for cj in channels
            ]
            for ci in channels
        ]
    )
    K = 0.5 * (K + K.T)
    return K, B, channels, surf, z0, zh, Z, D, wr, wz, r


@lru_cache(maxsize=128)
def _eigensolve(m, R, H, nr, nz, max_hz, density):
    K, _, _, surf, *_ = _stiffness(m, R, H, nr, nz)
    scale = YS / (density * np.pi * R**2 * H) / (2 * np.pi) ** 2
    vals, vecs = eigh(K, subset_by_value=(1.0 / scale, max_hz**2 / scale))
    # Mean cos²(m theta) is 1/2 for m>0, 1 for m=0.
    front = -(np.sqrt(2.0) if m else 1.0) * (surf @ vecs[-nr * nz :, :])
    return np.sqrt(vals * scale), front


def acoustic(r, m, *, R=0.225, H=0.30, nr=12, nz=12, max_hz=100e3, density=2200.0):
    """Return (Hz[nmode], axial height[nmode,len(r)]) times cos or sin m theta.
    Every mode has unit volume-RMS vector displacement. Excludes rigid modes
    and m=0 pure torsion, which gives no surface-normal coupling.
    """
    f, U = _eigensolve(m, R, H, nr, nz, max_hz, density)
    return f.copy(), U.T @ radial(np.asarray(r), R, m, nr)[0].T


@lru_cache(maxsize=72)
def kernel(m, R=0.225, H=0.30, nr=16, nz=14, T=295.0, stack=STACK):
    """Galerkin response matrices for one e^(im theta) pressure harmonic."""
    K, B, channels, surf, z0, zh, Z, D, wr, wz, r = _stiffness(m, R, H, nr, nz)
    A = np.pi * R**2
    V = A * H
    eye = np.eye(nr)
    n = nr * nz
    # Displacement mass Gram = V I. Null space represents floating rigid modes.
    rigid = np.zeros((len(K), 0))
    if m == 0:
        rigid = np.zeros((len(K), 1))
        rigid[-n] = 1.0
        K[-n, -n] += V / R**2
    if m == 1:
        null = 1 if m == 0 else 2
        eig, rigid = eigh(K, subset_by_index=[0, null - 1])
        if np.max(abs(eig)) > 1.0e-7 * V / R**2:
            raise ArithmeticError("unexpected rigid-mode stiffness")
        K += rigid @ rigid.T * V / R**2
    cf = cho_factor(K)

    def solve(f):
        u = cho_solve(cf, f - rigid @ (rigid.T @ f))
        return u - rigid @ (rigid.T @ u)

    f = np.zeros((len(K), nr))
    f[-n:, :] = surf.T * A
    u = solve(f)
    sub = f.T @ u
    div = np.hstack(
        [np.kron(gram(B, a, wr), gram(Z, j, wz)) for a, j in [c[-1] for c in channels]]
    )
    # Divergence of a higher-helicity component of radial order N can reach
    # scalar order N; project to one extra radial mode for TE gradients.
    E, Ed = radial(r, R, m, nr + 1)
    Ex = m * E / r[:, None]
    dive = np.hstack(
        [np.kron(gram(E, a, wr), gram(Z, j, wz)) for a, j in [c[-1] for c in channels]]
    )
    lap = np.kron(gram(Ed, Ed, wr) + gram(Ex, Ex, wr), H * np.eye(nz)) + np.kron(
        A * np.eye(nr + 1), gram(D, D, wz)
    )
    tr = dive @ u / V
    ste = tr.T @ (lap @ tr)
    # TO and CB coating functionals. Vectors span all normalized pressure drives.
    front = [surf @ v for v in np.split(u, len(channels))]
    ee, tt, gt = [sum(c[s][0] @ a for c, a in zip(channels, front)) for s in (0, 1, 3)]
    cb, to, floor = coat_mats(ee, tt, gt, B, wr, stack)
    # Steady diffusion with linearized radiative boundary loss, surface heating.
    rim = radial(np.array([R]), R, m, nr)[0]
    rad = 0.93 * np.kron(
        A * eye, z0.T @ z0 + zh.T @ zh
    ) + 0.91 * 2 * np.pi * R * H * np.kron(rim.T @ rim, np.eye(nz))
    heat = KAPPA * lap[:n, :n] + 4 * 5.670374419e-8 * T**3 * rad
    temp = cho_solve(cho_factor(heat), A * surf.T)
    # Build influence with reciprocity; keep dynamics factors for feedback tests.
    heat2height = -ALPHA / (1 - 2 * NU) * (div @ u).T / A
    return dict(
        coat=cb,
        to=to,
        sub=sub,
        ste=ste,
        thin=A * eye,
        bulge=heat2height @ temp,
        lens=DNDT * H * temp[::nz, :],
        heat=heat,
        heat2height=heat2height,
        q2heat=A * surf.T,
        temp=surf @ temp,
        press=-front[-1] / YS,
        floor=floor,
        **extra_mats(ee, tt, gt, B, wr),
    )


def measure(
    r,
    I,
    *,
    R=0.225,
    H=0.30,
    nr=16,
    nz=14,
    mmax=12,
    absorbed=0.75,
    T=295.0,
    stack=STACK,
    normalize=True,
):
    """Raw quadratic factors before spectral constants. See evaluate for ratios."""
    r = np.asarray(r, dtype=float)
    I = np.asarray(I)
    if np.iscomplexobj(I) or I.ndim not in (1, 2) or I.shape[0] != len(r):
        raise ValueError("expected real radial or polar profile")
    if np.any(np.diff(r) <= 0) or r[0] < 0 or r[-1] > R + 1e-9:
        raise ValueError("radii must ascend from beam center to at most R")
    a = I[:, None] if I.ndim == 1 else I
    q = a.shape[1]
    x, wx = quad(max(220, 3 * nr + mmax + 5, min(512, len(r))))
    wr = 2 * np.pi * x * R**2 * wx
    p = CubicSpline(r, a, axis=0)(x * R)
    p[x * R > r[-1] + 1.5 * (r[-1] - r[-2])] = 0
    area = np.pi * R**2
    norm = wr @ p.mean(axis=1)
    if normalize:
        if abs(norm) < 1.0e-14 * wr @ np.abs(p).mean(axis=1):
            raise ValueError("zero-average pressure needs normalize=False")
        if not norm:
            raise ValueError("pressure is identically zero")
        p = p / norm
    fq = np.fft.rfft(p, axis=1) / q
    raw = {k: 0.0 for k in ("thin", "coat", "to", "sub", "ste", "a0", "a1", "a2", "a3")}
    shape = {
        k: np.zeros((len(r), q // 2 + 1), complex)
        for k in ("bulge", "lens", "temp", "press")
    }
    thin = wr @ (p**2).mean(axis=1)
    for m in range(min(q // 2, mmax) + 1):
        h = 1 if (m == 0 or 2 * m == q) else 2
        if h * wr @ abs(fq[:, m]) ** 2 < 1.0e-15 * thin:
            continue
        K = kernel(m, R, H, nr, nz, T, stack)
        c = radial(x * R, R, m, nr)[0].T @ (wr * fq[:, m]) / area
        for k in raw:
            raw[k] += h * quadratic(c, K[k])
        B = radial(r, R, m, nr)[0]
        for k in shape:
            shape[k][:, m] = B @ (K[k] @ c) * (absorbed if k != "press" else 1.0)
    # Estimate unresolved surface-local contributions only.
    miss = max(0.0, thin - raw["thin"])
    cb, to, _ = half_constants(stack)
    raw["thin"] = thin
    raw["coat"] += miss * cb
    raw["to"] += miss * to
    for j, v in enumerate(half_vector()):
        raw["a" + str(j)] += miss * v
    raw.update(stack_psds(raw))
    raw["miss"] = miss / max(thin, 1.0e-300)
    raw["norm"] = float(norm)
    for k, field in shape.items():
        raw[k] = np.fft.irfft(field * q, n=q, axis=1).reshape(I.shape)
    return raw


@lru_cache(maxsize=32)
def reference(wref, R, H, nr, nz, T, stack):
    r = np.linspace(0, R, 501)
    return measure(
        r, np.exp(-2 * (r / wref) ** 2), R=R, H=H, nr=nr, nz=nz, T=T, stack=stack
    )


def evaluate(
    r,
    I,
    *,
    R=0.225,
    H=0.30,
    nr=16,
    nz=14,
    mmax=12,
    absorbed=0.75,
    wref=0.062,
    T=295.0,
    stack=STACK,
):
    """Relative PSD vs Gaussian exp(-2r²/wref²) and SI fields on the input grid.
    r in m, I radial or [r,theta] real. Use physical nonnegative intensity for heat.
    bulge is front face height toward incident beam, lens is one-way thermo-refractive OPD.
    press is front height per newton INWARD applied. miss is unrepresented L² fraction.
    """
    val = measure(
        r, I, R=R, H=H, nr=nr, nz=nz, mmax=mmax, absorbed=absorbed, T=T, stack=stack
    )
    ref = reference(wref, R, H, nr, nz, T, stack)
    for k in ("thin", "coat", "sub", "ste", "to", *stack_psds(val)):
        val[k] /= ref[k]
    return val
