import numpy as np


def report(e):
    r = e[np.argmax(e.real)]
    band = e[(e.imag > 6) & (e.imag < 80)]
    z = band[np.argmax(band.real)] if len(band) else r
    return dict(
        rhp=int(sum(e.real > 0)),
        real=r.real,
        imag=abs(r.imag),
        science_real=z.real,
        science_imag=z.imag,
    )


import suite as s, closed
import numpy as np
from scipy import linalg as la
from multiprocessing import get_context
from dataclasses import replace
from unittest.mock import patch
import csv, os, copy


def branches(L):
    e = s.poles(L)
    star = report(e)
    z = complex(star["real"], star["imag"])
    w = complex(star["science_real"], star["science_imag"])
    root, rerr, rstep = s.refine(L, z)
    sc, serr, sstep = s.refine(L, w)
    return e, dict(
        **star,
        pade_real=z.real,
        pade_imag=z.imag,
        pade_science_real=w.real,
        pade_science_imag=w.imag,
        root_residual=rerr,
        science_residual=serr,
        root_step=rstep,
        science_step=sstep,
    ) | dict(
        real=root.real,
        imag=abs(root.imag),
        science_real=sc.real,
        science_imag=abs(sc.imag),
    )


def loop(L, common):
    y = copy.copy(L)
    if not common:
        y.g = replace(L.g, cg=0.0, dg=0.0)
    return y


def wind(L, r, density=1, extend=50000):
    # Capture the archived grid without modifying it. Check narrow features
    # by adding log skirts at both refined positive pole frequencies.
    cache = {}
    with patch(
        "closed.np.savez_compressed", side_effect=lambda path, **kw: cache.update(kw)
    ):
        wa, step, n = s.winding(L, density, save_path="memory", extend=extend)
    vals = dict(zip(cache["f"], cache["sign"]))
    for k in ("", "science_"):
        f0 = r[k + "imag"]
        w = max(abs(r[k + "real"]), 1e-9)
        for f in (
            f0
            + w
            * np.r_[0.0, np.geomspace(0.05, 300.0, 30), -np.geomspace(0.05, 300.0, 30)]
        ):
            if 0 < f < extend and f not in vals:
                vals[f] = L.scalar(1j * f)
    for _ in range(30):
        x = np.array(sorted(vals))
        v = np.array([vals[t] for t in x])
        delta = abs(np.angle(v[1:] / v[:-1]))
        if max(delta) < 0.17:
            break
        for k in np.flatnonzero(delta >= 0.17):
            f = (x[k] + x[k + 1]) * 0.5
            vals[f] = L.scalar(1j * f)
    ph = np.unwrap(np.angle(v))
    w = (ph[0] - ph[-1]) / np.pi
    return dict(
        winding=w,
        grid_winding=wa,
        step=max(delta),
        points=len(vals),
        extend=extend,
        density=density,
    )


def check(L, deep=False):
    e, r = branches(L)
    r.update(wind(L, r, 2 if deep else 1, 200000 if deep else 50000))
    if abs(r["winding"] - r["rhp"]) > 0.01:
        r.update(wind(L, r, 3, 200000))
    agree = (
        abs(r["winding"] - r["rhp"]) < 0.01
        and ((r["rhp"] > 0) == (r["real"] > 0))
        and r["step"] < 0.18
    )
    r.update(
        agree=int(agree), stable=int(agree and r["rhp"] == 0 and r["science_real"] < 0)
    )
    return r
