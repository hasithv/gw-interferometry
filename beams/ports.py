"""Eliminate the two arms in the common/differential basis. Replay saved quadratures."""

import numpy as np
from scipy.interpolate import PchipInterpolator
import budget as b

f = b.F


def adj(x):
    return np.swapaxes(x.conj(), -1, -2)


def dual(a, c):
    d = np.zeros(a.shape[:-2] + (4, 4), complex)
    d[..., :2, :2] = a
    d[..., 2:, 2:] = c
    X = np.kron(np.array([[1, -1], [1, 1]]) / np.sqrt(2), np.eye(2))
    return X @ d @ X.T


class Port:
    def __init__(self, z, i):
        self.g = z["f0"][i]
        self.P = z["p"][i].mean()
        self.loss = z["loss"][i]
        self.T = z["pr"][i]
        self.R = dual(*z["R"][i].transpose(1, 0, 2, 3))
        self.V = dual(*z["V"][i].transpose(1, 0, 2, 3))
        a, c = z["H"][i].transpose(1, 0, 2)
        self.S = np.column_stack((a + c, a - c))[:, :, None] / 2
        self.cache = {}

    def recycle(self, sr):
        if sr in self.cache:
            return self.cache[sr]
        rs, ts = np.sqrt(1 - sr), np.sqrt(sr)
        l = b.SEC0 * 1e-6
        E = np.exp(-2j * np.pi * self.g * b.LSEC / b.C)
        Z = E * np.sqrt(1 - l)
        ep = np.exp(-2j * np.pi * self.g * 57.6 / b.C)
        fb = np.column_stack((-rs * E * Z, np.sqrt(1 - self.T) * ep**2)).repeat(
            2, axis=1
        )
        A = np.zeros((len(E), 2, 3), complex)
        A[:, 0, 0] = ts * E
        A[:, 0, 2] = -rs * E * np.sqrt(l)
        A[:, 1, 1] = np.sqrt(self.T) * ep
        B = (
            ts
            * Z[:, None, None]
            * np.linalg.inv(np.eye(4) - self.R * fb[:, None, :])[:, 1:2, :]
        )
        C = (B @ self.R @ np.kron(A, np.eye(2)))[:, 0, :]
        C[:, 1] += rs
        C[:, 5] += ts * np.sqrt(l)
        n = (B @ self.V @ adj(B))[:, 0, 0].real + np.sum(abs(C[:, 2:]) ** 2, axis=1)
        val = C[:, 0], C[:, 1], n, abs((B @ self.S)[:, 0, 0])
        self.cache[sr] = val
        return val

    def psd(self, x):
        g, d, sr = x
        a, c, n, h = self.recycle(sr)
        u, v = b.filter_pair(self.g, g, d)
        va, vs = b.squeeze()
        A = abs(a * u + c * v) ** 2
        D = abs(c * u - a * v) ** 2
        N = (
            b.TOUT
            * (n + abs(a) ** 2 + abs(c) ** 2 + b.TIN * ((va - 1) * A + (vs - 1) * D))
            + 1
            - b.TOUT
        )
        raw = b.VAC2 * N / (b.TOUT * h**2)
        model = b.quantum(power=self.P, loss_ppm=self.loss, srm=sr, fc=(g, d))["psd"]
        anchor = PchipInterpolator(np.log(f), np.log(model))(np.log(self.g))
        y = PchipInterpolator(np.log(self.g), np.log(raw) - anchor)(np.log(f))
        return model * np.exp(y) * b.REF["q"] ** 2 / b.quantum()["psd"]
