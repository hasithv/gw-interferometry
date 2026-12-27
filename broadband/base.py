from wave import *
from scipy.linalg import eigvals
from scipy.optimize import root as solve


def eig(p, order=1, damp=0):
    # first order Taylor or [1/1] Pade. scale frequency in 20 Hz
    n = 2 * p.n
    m = len(p.mu)
    tau = 2 * np.pi * 20 * p.dely
    A = p.M0 + p.M1
    B = (0.5 * (p.M0 - p.M1) if order == 2 else -p.M1) * tau
    I = np.eye(m)
    B[n:, n:] += np.diag(p.drag + damp)
    C = np.zeros((n + 2 * m, n + 2 * m), complex)
    D = C.copy()
    C[:-m, :-m] = A
    C[n:-m, -m:] = B[n:, n:]
    C[-m:, -m:] = -I
    D[:-m, :-m] = B
    D[n:-m, n:-m] = 0
    D[n:-m, -m:] = I
    D[-m:, n:-m] = I
    z = eigvals(-C, D, check_finite=False)
    z = z[np.isfinite(z)] * 20
    return z[np.isfinite(z) & (abs(z) < 5000)]


def exact(p, z):
    # Newton refinement via eigenvector inverse iteration at approximate root
    s = z * 2 * np.pi
    b = np.ones(p.size, dtype=complex)
    for _ in range(16):
        M = p.matrix(s)
        J = M.copy()
        J.data = -p.mm[1] * p.delays * np.exp(-s * p.delays) + 2 * s * p.mm[2]
        J.data[p.mm[2] != 0] += p.drag / (2 * np.pi * 20)
        y = splu(M).solve(J @ b)
        i = np.argmax(abs(y))
        ds = b[i] / y[i]
        s -= ds
        b = y / y[i]
        if abs(ds) < 1.0e-9:
            break
    return s / (2 * np.pi), max(abs(p.matrix(s) @ b)), b


import csv, json
from scipy.optimize import minimize, least_squares


def inp(k="B"):
    return parse(root / "inputs" / (k + ".kat"))


def refl(a, k):
    return 1 - val(a, (k, 2)) - val(a, (k, 3))


def shift(a, **kw):
    return mod(a, {(k, 4): val(a, (k, 4)) + v for k, v in kw.items()})


def amp(a, k):
    return np.sqrt(max(0, refl(a, k))) * np.exp(
        2j * np.deg2rad(val(a, (k, 4))) / (np.sqrt(2) if k.startswith("BS") else 1)
    )


def powers(p):
    m = ["M1", "M3"] if "M1" in p.idx else ["MB1_3_r", "MB2_2_d"]
    return dict(
        PX=abs(p.b[p.idx[m[0]][1]]) ** 2 / 1e6,
        PY=abs(p.b[p.idx[m[1]][1]]) ** 2 / 1e6,
        PDmax=max(abs(p.b[p.w != 0])) ** 2 * 1e3,
    )


def roots(p):
    z = eig(p, 2)
    ret = []
    for seed in z[(z.imag >= -1e-4) & (abs(z) > 0.003) & (z.real > -2000)]:
        try:
            v, res, b = exact(p, seed)
        except (ValueError, RuntimeError, OverflowError):
            continue
        if res < 2e-6 and abs(v) > 0.002 and all(abs(v - u) > 0.0001 for u in ret):
            ret.append(v)
    return sorted(ret, key=lambda u: -u.real)
