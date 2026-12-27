"""Offline calibration from A# Figs 3 and 5 and LALSimulation IMRPhenomD."""

from pathlib import Path
from hashlib import sha256
import numpy as np
import pymupdf
import lal
import lalsimulation as lalsim
from scipy.stats import qmc
from scipy.interpolate import interp1d

import sys, urllib.request

ROOT = Path(__file__).resolve().parent.parent / "replay" / "calibration"
ROOT.mkdir(exist_ok=True, parents=True)
sources = {
    "baseline.pdf": (
        "https://arxiv.org/pdf/2608.11673",
        "45c27fc0522385aa0fb213bba7e1a815e892a6a910982ffbc0ba8f91b744332a",
    ),
    "v2.txt": (
        "https://dcc.ligo.org/public/0186/T2300041/002/Asharp_strain.txt",
        "7aeb7ba0d07db317844cfbc75a52a775b58761404e07d825b7fc6d1b82806ea3",
    ),
}


def chart(doc, i, f, labels):
    p = doc[i].get_drawings()
    # vector major grid lines at 10, 100 Hz and 1e-24, 1e-23 Hz^(-1/2)
    x0, x1 = (p[j]["rect"].x0 for j in (2, 4))
    y0, y1 = (p[j]["rect"].y0 for j in (66, 68))
    out = {}
    for j, label in enumerate(labels.split()):
        lines = p[138 + j]["items"]
        assert all(line[0] == "l" for line in lines)
        x, y = np.array([line[1] for line in lines] + [lines[-1][2]]).T
        lx = 1.0 + (x - x0) / (x1 - x0)
        ly = -24.0 + (y - y0) / (y1 - y0)
        assert (np.diff(lx) > 0).all()
        if label in ("sus", "seis", "total"):
            # Regions above the panel at very low frequencies contribute negligibly.
            # Preserve plotted peak. Interpolate gaps only where no curve was drawn.
            a = np.interp(
                np.log10(f), lx, ly, left=-20, right=-28 if label != "total" else ly[-1]
            )
        else:
            a = interp1d(lx, ly, bounds_error=False, fill_value="extrapolate")(
                np.log10(f)
            )
        out[label] = 10**a
    return out


def waveform(m):
    # Exact LAL masses in SI and luminosity distance 1 Mpc.
    fs = np.geomspace(2.0, 13000.0, 4096)
    F = lal.CreateREAL8Vector(len(fs))
    F.data[:] = fs
    hp, hc = lalsim.SimInspiralChooseFDWaveformSequence(
        0.0,
        m * lal.MSUN_SI,
        m * lal.MSUN_SI,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1e6 * lal.PC_SI,
        0.0,
        lal.CreateDict(),
        lalsim.IMRPhenomD,
        F,
    )
    return np.array([fs, abs(hp.data.data)])


def orientation():
    # Inclination, cos(theta), phi and polarization. Sign symmetries remove two hemispheres.
    ci, ct, phi, psi = qmc.Sobol(4, scramble=True, seed=6782).random_base2(20).T
    u = (1 + ct * ct) / 2 * np.cos(2 * np.pi * phi)
    v = ct * np.sin(2 * np.pi * phi)
    fp = u * np.cos(2 * np.pi * psi) - v * np.sin(2 * np.pi * psi)
    fc = u * np.sin(2 * np.pi * psi) + v * np.cos(2 * np.pi * psi)
    w = np.hypot(fp * (1 + ci * ci) / 2, fc * ci)
    print("Euclidean horizon/range", np.mean(w**3) ** (-1 / 3))
    return np.quantile(w, np.linspace(0.0, 1.0, 8193))


def main():
    for name in ["baseline.pdf", "v2.txt"]:
        url, expected = sources[name]
        if not (ROOT / name).exists() and "--fetch" in sys.argv:
            urllib.request.urlretrieve(url, ROOT / name)
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong version of {name}. See DATA.md")
    doc = pymupdf.open(ROOT / "baseline.pdf")
    f, dcc = np.loadtxt(ROOT / "v2.txt").T
    out = chart(doc, 17, f, "total q seis nn sus cb ct sb st gas")
    opt = chart(doc, 27, f, "total q seis nn sus coat sb st gas")
    for data in (out, opt):
        total = np.sqrt(sum(v**2 for k, v in data.items() if k != "total"))
        print(
            "100 Hz 1e-24 ASD",
            {k: round(np.interp(100, f, v) * 1e24, 4) for k, v in data.items()},
        )
        band = (f > 10) & (f < 2000)
        print(
            "ASD ratio 5/50/95% to plotted total and DCC v2",
            *[
                np.quantile(total[band] / v[band], [0.05, 0.5, 0.95])
                for v in [data["total"], dcc]
            ],
        )
    np.savez_compressed(
        ROOT / "reference.npz",
        f=f,
        dcc=dcc,
        **out,
        **{"opt" + k: v for k, v in opt.items()},
        bns=waveform(1.4),
        bbh=waveform(30),
        orient=orientation(),
    )
    with (
        np.load(ROOT / "reference.npz") as new,
        np.load(Path(__file__).with_name("reference.npz")) as old,
    ):
        for k in old.files:
            np.testing.assert_allclose(new[k], old[k], rtol=1e-6, atol=0)
    print("Calibration matches the reference arrays.")


if __name__ == "__main__":
    main()
