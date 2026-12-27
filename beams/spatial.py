"""Cylindrical Fresnel solver. Weights absorb radial Jacobian and angular average."""

from pathlib import Path
from scipy.interpolate import CubicSpline
import numpy as np, scipy.linalg as la
from scipy.special import jv, roots_legendre, eval_genlaguerre, eval_hermite, iv, i0e
from scipy.optimize import minimize, minimize_scalar
from functools import lru_cache
import csv
from numpy.linalg import norm, solve

D = Path(__file__).resolve().parent
data = D / "designs"
data.mkdir(exist_ok=True)
a0 = 0.225 * 16 / 17
L0 = 4000.0
wl = 1064e-9
k = 2 * np.pi / wl
c0 = 299792458.0
P0 = 1.5e6
fsr = c0 / (2 * L0)


def dot(a, b):
    return np.vdot(a, b)


class Grid:
    def __init__(self, n=72, a=a0, L=L0):
        self.a = a
        self.L = L
        self.n = n
        x, b = roots_legendre(n)
        self.r = r = (x + 1) * a / 2
        self.b = b * r * a / 2
        self.hc = k * r * r / 2 / L
        self.mu = k / L
        self.weight = np.sqrt(2 * np.pi * self.b)
        self.x = r / a
        self.fsr = c0 / 2 / L

    @lru_cache(None)
    def T(self, m=0):
        return (
            self.mu
            * np.sqrt(np.outer(self.b, self.b))
            * jv(m, self.mu * np.outer(self.r, self.r))
        )

    @lru_cache(None)
    def P(self, m=0):
        u = np.exp(1j * self.hc)
        return (-1j) ** (m + 1) * np.outer(u, u) * self.T(m)

    def S(self, h, m=0):
        t = np.exp(-1j * k * h)
        return self.P(m) * np.outer(t, t)

    def gauss(self, w, branch=-1):
        g = branch * np.sqrt(1 - (wl * self.L / (np.pi * w * w)) ** 2)
        return self.r**2 * (1 - g) / (2 * self.L)

    def LG(self, w, p=0, m=0):
        x = 2 * (self.r / w) ** 2
        y = self.weight * np.exp(-x / 2) * x ** (m / 2) * eval_genlaguerre(p, m, x)
        return y / norm(y)

    def mesa(self, b, branch=-1):
        # nonspreading waist w0=sqrt(lambda L / 2pi) translated over disk. evaluate field at L/2
        w = np.sqrt(wl * self.L / np.pi)
        x, q = roots_legendre(80)
        d = (x + 1) * b / 2
        t = (1 - 1j) / w**2
        y = (
            np.exp(-t * (self.r[:, None] ** 2 + d**2))
            * iv(0, 2 * t * np.outer(self.r, d))
            @ (q * d)
        )
        h = np.unwrap(np.angle(y)) / k
        h -= h[0]
        if branch < 0:
            h = self.r**2 / self.L - h
        v = abs(y) * self.weight
        return h, v / norm(v)

    def mode(self, h, m=0, v=None):
        s = self.S(h, m)
        d, B = la.eig(s, check_finite=False)
        j = abs(d).argmax() if v is None else abs(v.conj() @ B).argmax()
        u = B[:, j]
        u *= np.exp(-1j * np.angle(u[abs(u).argmax()]))
        return d[j], u, d

    def thin(self, u):
        return np.sqrt(np.pi * np.sum(abs(u) ** 4 / self.weight**2))  # 1/w_equiv

    def info(self, h, m=0, v=None):
        e, u, d = self.mode(h, m, v)
        t = self.thin(u)
        a = 1 - abs(e) ** 4
        return dict(
            ppm=a * 1e6,
            weq=1 / t,
            e=abs(e),
            phase=np.angle(e),
            radialHz=np.sort(
                abs(np.angle((d[abs(d) >= 0.99] / e) ** 2)) * self.fsr / 2 / np.pi
            )[1]
            if sum(abs(d) >= 0.99) > 1 and abs(e) >= 0.99
            else np.nan,
            overlap=abs(dot(v, u)) ** 2 if v is not None else 1.0,
        )

    def response(self, h, m=0, v=None, order=1):
        e, u, d = self.mode(h, m, v)
        J = self.S(h, abs(m + order)) / e
        b = self.r * u / np.sqrt(2)
        ans = {}
        for sg, name in [(1, "same"), (-1, "opp")]:
            # tilt drive i k r (1+sg*J) at half-mirror surfaces
            z = solve(np.eye(self.n) - sg * J, 1j * k * (b + sg * J @ b))
            ans[name] = 2 * np.vdot(b, z).real
            ans[name + "ppm"] = (
                norm(z - 1j * k * b) ** 2 * 1.0e-12
            )  # incident mode defect ppm per nrad squared
        return ans

    @lru_cache(None)
    def basis(self):
        # Finite Hankel eigenvectors sorted by absolute throughput.
        d, B = la.eigh(self.T())
        j = np.argsort(abs(d))[::-1]
        d = d[j]
        B = B[:, j]
        return d, B * np.where(d > 0, 1.0, 1j)


@lru_cache(None)
def surface(name):
    v = np.loadtxt(data / (name + ".csv"), delimiter=",", skiprows=1)
    return CubicSpline(v[:, 0], v[:, 1:], extrapolate=True)


def read(g, name, scale=1.0, hscale=1.0):
    q = surface(name)
    h, E = q(np.minimum(g.r / scale, q.x[-1])).T
    E = E * g.weight
    return h * hscale, E / norm(E)


def split_grid(n=126, R=0.17):
    g = Grid(n)
    parts = []
    i = int(n * R / g.a) - 8
    for lo, hi, nr in [(0.0, R, i), (R, g.a, n - i)]:
        x, w = roots_legendre(nr)
        r = lo + (hi - lo) * (x + 1) / 2
        parts.append((r, w * r * (hi - lo) / 2))
    g.r, g.b = map(np.concatenate, zip(*parts))
    g.x = g.r / g.a
    g.weight = np.sqrt(2 * np.pi * g.b)
    g.hc = k * g.r**2 / 2 / g.L
    return g


def xy(g, nt):
    th = np.arange(nt) * 2 * np.pi / nt
    return np.outer(np.cos(th), g.r), np.outer(np.sin(th), g.r)


@lru_cache(None)
def packs(g, mmax):
    b = []
    for m in range(mmax + 1):
        d, A = la.eigh(g.T(m), check_finite=False)
        ids = abs(d) > 1.0e-11
        b.append((d[ids] * (-1j) ** (m + 1), A[:, ids]))
    return b


def ip(a, b):
    return np.sum(a.conj() * b, axis=(-2, -1))


def energy(a):
    return ip(a, a).real


def normalized(a):
    return a / np.sqrt(energy(a))[..., None, None]


class Polar:
    def zernike(self, H, n=6, weighted=False):
        # radial Jacobi basis through total degree n. Optional intensity weighting
        from finite import radial

        X, Y = self.x, self.y
        g = self.g
        t = np.arctan2(Y, X)
        cols = []
        for m in range(n + 1):
            v = radial(g.r, g.a, m, (n - m) // 2 + 1)[0]
            for f in [np.cos, np.sin][: 1 + (m > 0)]:
                cols.extend((f(m * t)[:, :, None] * v).transpose(2, 0, 1))
        A = np.array(cols).reshape(len(cols), -1)
        w = abs(self.u) ** 2 if weighted else g.b
        Aw = (A.reshape(len(cols), *X.shape) * w).reshape(A.shape)
        C = solve(Aw @ A.T, Aw @ H.reshape(2, -1).T)
        return H - (C.T @ A).reshape(H.shape)


class Drive:
    def P(self, y):
        x = np.zeros_like(y)
        for ix, B, d, W in self.a.bloc:
            tmp = np.einsum("mnr,mn->mr", B, y[ix]) * d
            x[ix] = np.einsum("mnr,mr->mn", B, tmp)
        return x * self.q
