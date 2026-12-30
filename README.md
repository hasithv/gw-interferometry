# Two design studies in gravitational-wave interferometry

How much can we change an interferometer before its readout notices? How much can we widen a laser spot before diffraction costs more than the reduction in thermal noise?

This repository accompanies two numerical investigations. The reports explain the models and the experiments that could have disproved them. The code reconstructs the optical settings, computes the spectra and checks them against saved results. All performance numbers are simulations.

**Coming from the [blog post](https://hasithv.github.io/posts/gw-detector-broadband/)?** The [figure and data index](GUIDE.md) connects each figure to the derivation, simulation inputs and table rows. For the worked 15% repair, see sections 3–4 of the broadband report. The beam report separates the three power comparisons in section 4.

| Study | Read the manuscript | Run the study | Inspect the numbers |
|---|---|---|---|
| Zoo Broadband, M6 and the seven-mirror redesign | [PDF](reports/broadband.pdf) · [LaTeX](reports/broadband.tex) | [Broadband guide](broadband/README.md) | [Repairs](results/free.csv) · [Transfer](results/transfer.csv) · [Control](results/controlled.csv) |
| C5 asymmetric arm beams and binary neutron star range | [PDF](reports/beams.pdf) · [LaTeX](reports/beams.tex) | [Beam guide](beams/README.md) | [Comparison](results/comparison.csv) · [Power settings](results/firm.csv) |

## 1. Why does mirror M6 matter?

In the nine-mirror reconstruction of [Krenn, Drori and Adhikari's broadband layout](https://doi.org/10.1103/PhysRevX.15.021012), a fluctuation travels directly to the readout and also moves the mirrors. The two resulting signals nearly cancel. Changing the power reflectivity of M6 from 6.5695% to 7% almost doubles the quantum strain noise at 30 Hz.

With M6 at 15%, five ways of restoring the same mechanical pole give 30 Hz noise values from **3.27 to 139.49**, in units of $10^{-25}/\sqrt{\mathrm{Hz}}$. Matching the complex optical width, arm mixing, carrier coupling and phases gives **2.603**, compared with **2.602** originally. Moving the detuning into the arms even allows removal of M6. The right-hand plot below preserves the other eight moving mirrors.

![The two repairs and their signed fractional errors from 30 to 5000 Hz](reports/figures/repairs.png)

The [original Zoo search file](broadband/inputs/sol00.kat) and the [nine-mirror reconstruction](broadband/inputs/two-pump.kat) are separate tests. Section 5 of the report derives removal, section 6 tests the larger network and section 7 adds control and a separate seven-mirror design. In our comparison P7b leads on quantum noise, Fast7 on combined noise. A well-tuned nine-mirror control comes close. The data support simplification and leave the optimal topology open.

## 2. Why make the two beam spots different?

The thicker end coating contributes more Brownian noise in the reference budget. The input spot must also fit through a tight launch pupil. The [C5 prescription](beams/designs/C5.npz) uses a broader spot on the end mirror. Under opposing 3 nrad tilts, the 1 MW study projects **698.7 Mpc** for C5 and **439.4 Mpc** for the baseline Gaussian.

![C5 and four comparison budgets at equal circulating power and with the same source ceiling](reports/figures/beams.png)

The conical beam is a closer competitor. At equal 0.50 MW per arm, the ranges are **657.9 and 651.6 Mpc** for C5 and the reconstructed cone. Under the same 340 W laser limit, with a fixed sustainable power selected separately for each design, they are **704.6 and 658.6 Mpc**. C5 depends on precise surface correction and sufficient reflective area. Its larger spot displacement creates a control problem that remains open.

## Reproduce locally

Use Python 3.12 on a CPU. No account, GPU or external simulator is needed for the default calculation. From a terminal on macOS or Linux, run

```sh
git clone https://github.com/hasithv/gw-interferometry.git
cd gw-interferometry
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reference_checks.py
python reproduce.py
python reference_checks.py --replay
```

[reference_checks.py](reference_checks.py) checks the optical path sums, pump calculation, spring components and figure values using the original decks and saved tables. Its optional `--replay` mode reads the regenerated spectra and intervention rows after both studies have run. The tilt scans and reference budget come from the archived inputs in both modes.

Run one study with `python reproduce.py --study broadband` or `python reproduce.py --study beams`. For a fast first experiment try `python broadband/example.py 0.15`. Replace `0.15` with `0.999` to see a failure.

- **Offline replay** generates fresh tables and plots under `replay/`. The [publication tables](results/) stay unchanged. The broadband calculation solves the delayed network from its decks. The beam calculation starts from saved two-arm responses and recomputes mechanical coupling, readout optimization, noise and range.
- **Independent checks** use [FINESSE 2](broadband/README.md#independent-optical-check), or [reconstruct fields from public mirror maps](beams/README.md#rebuild-the-fields). Both studies include the final local design searches from saved starting points. Repeating the historical global discovery searches is outside this release.
- **Read the data** using the [input provenance and table guide](DATA.md). The broadband ASD uses scaled units and a 30–5,000 Hz band. Beam ASDs use SI units and the range integral spans 3–6,000 Hz. The two studies have separate noise assumptions.
- **Build the reports** with [Tectonic](https://tectonic-typesetting.github.io/). The LaTeX sources use regular article layout. From `reports/` run `tectonic broadband.tex` and `tectonic beams.tex`. Static schematics and publication plots live in [figures](reports/figures/). To use recalculated plots, copy the six PNGs from `replay/` there first.

The reference replay used CPython 3.12.13, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2 on macOS. Small differences across BLAS libraries and optimizer versions are expected. Use [the tested versions](requirements-tested.txt) for a closer comparison. Assertions are part of the checks, so leave Python optimization off.

These independent, AI-assisted research notes are not an official LIGO or Detector Zoo analysis. The two manuscripts discuss prior work, model assumptions and failure cases.
