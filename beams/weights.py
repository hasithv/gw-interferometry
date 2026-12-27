"""Assess reference beam and thermal partitions with GWINC Aplus, modified cylinder."""

import numpy as np
import gwinc
from gwinc.ifo.noises import arm_cavity
from gwinc.noise.coatingthermal import (
    mirror_struct,
    coating_brownian,
    coating_thermooptic,
)
from gwinc.noise.substratethermal import substrate_brownian, substrate_thermoelastic


def inspect(name="Aplus", itmr=None):
    ifo = gwinc.load_budget(name).ifo
    if itmr is not None:
        ifo.Optics.Curvature.ITM = itmr
    ifo.Materials.MassRadius = 0.225
    ifo.Materials.MassThickness = 0.30
    ifo.Materials.Substrate.Temp = 295.0
    cavity = arm_cavity(ifo)
    f = np.array([30.0, 100.0, 300.0])
    result = []
    for optic in ["ITM", "ETM"]:
        mirror = mirror_struct(ifo, optic)
        w = cavity["wBeam_" + optic]
        print(name, optic, w, "layers", len(mirror.Coating.dOpt))
        cb = coating_brownian(f, mirror, ifo.Laser.Wavelength, w)
        ct = coating_thermooptic(f, mirror, ifo.Laser.Wavelength, w)[0]
        sb = substrate_brownian(f, ifo.Materials, w)
        alpha = ifo.Materials.Substrate.Alphas
        ifo.Materials.Substrate.Alphas = 0.0
        bulk = substrate_brownian(f, ifo.Materials, w)
        ifo.Materials.Substrate.Alphas = alpha
        print("surface/total substrate", optic, 1 - bulk / sb)
        st = substrate_thermoelastic(f, ifo.Materials, w)
        result.append(np.stack([cb, ct, sb, st]))
    a, b = result
    np.set_printoptions(precision=6)
    print("ITM fraction (cb, ct, sb, st rows at 30,100,300 Hz)")
    print(a / (a + b))
    print(
        "Combined strain ASD at 100 Hz",
        np.sqrt(2 * (a + b)[:, 1]) / ifo.Infrastructure.Length,
    )


if __name__ == "__main__":
    inspect("Aplus")
    inspect("aLIGO")
    inspect("Aplus", 1934)
