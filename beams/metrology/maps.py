"""LIGO T2200149 maps. X,Y in metres. Heights in m. No HDF5 dependency at evaluation."""

from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from functools import lru_cache

root = Path(__file__).resolve().parent
HOLDOUT = (("ITM07", "ETM13"), ("ITM08", "ETM15"))
ALL = sum(HOLDOUT, ())


@lru_cache(maxsize=24)
def native(name, correct="none"):
    if name not in ALL:
        raise ValueError(name)
    with np.load(root / "processed" / (name + ".npz")) as dat:
        A = dat["z_nm"].astype(float) * 1e-9
    if correct == "none":
        return A
    # Fit unweighted core, half of normalized radius. Exactly four allowed terms.
    y, x = np.meshgrid(
        np.linspace(-1, 1, A.shape[0]), np.linspace(-1, 1, A.shape[1]), indexing="ij"
    )
    r = np.hypot(x, y)
    q = r <= 0.5
    c = np.linalg.lstsq(
        np.stack([np.ones_like(x[q]), x[q], y[q], r[q] ** 2], axis=1), A[q], rcond=None
    )[0]
    A -= c[0] + x * c[1] + y * c[2] + r * r * c[3]
    if correct == "radial":
        radii = np.linspace(0, 1, 801)
        theta = np.arange(1024) * 2 * np.pi / 1024
        avg = interpolate(
            A, np.outer(radii, np.cos(theta)), np.outer(radii, np.sin(theta))
        ).mean(1)
        A -= np.interp(r, radii, avg)
    elif correct != "focus":
        raise ValueError("correct must be 'none', 'focus' or 'radial'")
    return A


def interpolate(A, x, y):
    y, x = np.broadcast_arrays(y, x)
    return map_coordinates(
        A,
        [
            ((y + 1) * (0.5 * (A.shape[0] - 1))).ravel(),
            ((x + 1) * (0.5 * (A.shape[1] - 1))).ravel(),
        ],
        order=1,
        mode="nearest",
    ).reshape(x.shape)


def measured(name, X, Y, R=0.225, scale=1.0, correct="none", theta=0.0, dx=0.0, dy=0.0):
    """Stretch the original 160 mm measured radius to R, preserving native height.
    theta is in radians. Optional displacements move the map centre, not the beam.
    For dx,dy != 0 use the intersection with the actual mirror aperture.
    """
    a = (np.asarray(X) - dx) / R
    b = (np.asarray(Y) - dy) / R
    x = a * np.cos(theta) + b * np.sin(theta)
    y = b * np.cos(theta) - a * np.sin(theta)
    z = interpolate(native(name, correct), x, y)
    return np.where(a * a + b * b <= 1 + 1e-13, z * scale, 0.0)
