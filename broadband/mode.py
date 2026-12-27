from base import *
from scipy.linalg import eig as geig


def armnames(p):
    return ["M1", "M2", "M3", "M4"] if "M1" in p.idx else arms


def project(p, groups=None):
    # x_j=v_j X in nm, X = w^T x. Normalize projected rows exactly.
    m = armnames(p)
    g = groups if groups is not None else [{k: s for k, s in zip(m, [1, 1, -1, -1])}]
    W = np.array([[h.get(k, 0.0) for k in p.masses] for h in g])
    V = W.T / p.mu[:, None]
    V = V @ np.linalg.inv(W @ V)
    return W, V


def one(p, f, groups=None):
    s = 2j * np.pi * f
    N = 2 * p.n
    W, V = project(p, groups)
    a = p.matrix(s)
    lu = splu(a[:N, :N])
    b = a[:N, N:] @ V
    c = W @ a[N:, :N]
    x = lu.solve(p.R[:N], "T") * np.exp(-s / C)
    D = W @ a[N:, N:] @ V - c @ lu.solve(b)
    r = np.linalg.solve(D.T, -x @ b) @ W
    return p.detection(f, np.r_[x - lu.solve(r @ a[N:, :N], "T"), r], True)


def numbers(p, d):
    i = next(iter(p.sq))
    g, t = p.sq[i]
    a = d["x"][i] * np.exp(1j * t)
    b = d["y"][i] * np.exp(-1j * t)
    return np.array(
        [
            d["h"],
            np.sqrt(HV * 0.5 * d["q"].sum()),
            (a - b) * np.sqrt(HV * 0.5 * 10 ** (g / 10)),
            (a + b) * np.sqrt(HV * 0.5 / 10 ** (g / 10)),
            d["amp"],
            d["fr"],
        ]
    )


def fieldpoles(p):
    n = p.n
    A = p.M0[:n, :n] + p.M1[:n, :n]
    L = p.dely[:n] / 2
    B = (p.M0[:n, :n] - p.M1[:n, :n]) * L
    z, l, r = geig(-A, B, left=True)
    ids = [j for j in np.argsort(abs(z)) if np.isfinite(z[j])]
    return z[ids], l[:, ids].conj().T, r[:, ids], A, B
