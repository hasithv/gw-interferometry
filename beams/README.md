# Reproduce the C5 beam study

[Manuscript](../reports/beams.pdf) · [Comparison table](../results/comparison.csv) · [Input provenance](../DATA.md)

Run from repository root after setting up the [Python environment](../README.md#reproduce-locally). Three calculations are intentionally distinct.

| Protocol at 3 nrad opposing tilts | C5 range | Reconstructed cone | What is fixed |
|---|---:|---:|---|
| Nominal 1 MW target | 698.7 Mpc | 295.2 Mpc | Original 1 nrad settings. The cone hits the 340 W ceiling at 0.480 MW. |
| Equal arm power | 657.9 Mpc | 651.6 Mpc | Both at 0.50 MW per arm. |
| Common laser limit | 704.6 Mpc | 658.6 Mpc | Each design sustains its own constant arm power under the same 340 W ceiling. |

The cone recovers to 648.8 Mpc if retuned for the lower power. Look for `cone17`, case `3`, stage `recover` in [ranges.csv](../results/ranges.csv). The large nominal gap illustrates a mismatch of readout and available power.

## Replay from the saved optical fields

```sh
python reproduce.py --study beams
```

1. [score.py](score.py) loads the saved optical ports, recomputes motion and quantum noise at the requested power and fits three readout settings at opposing 1 nrad. [ports.py](ports.py) combines the two arms, loss covariance and squeezed quadratures. [budget.py](budget.py) integrates the source-frame range.
2. [evaluate.py](evaluate.py) chooses power recycling using the largest required laser power across three tilt cases. It then scores fixed 0.50 MW and maximum sustainable power separately, with each readout frozen after the 1 nrad fit.
3. [results.py](results.py) recomputes effective areas from intensity integrals, reconstructs spectra, checks the table values and exports the comparison. [publish_results.py](../publish_results.py) makes the CSVs and graphics in `replay/`.

The run checks the eight range triples to 0.25 Mpc. This numerical tolerance is much smaller than the unquantified uncertainty of an actual instrument. The optimistic row uses the same optical plant as the Gaussian with a different reference budget.

## Rebuild the fields

This slower CPU path overwrites the 28 saved responses in the working copy. Use a separate checkout if you want to keep the published binary files unchanged. Only the fetch step needs network access. The four [LIGO surface files](metrology/sources.json) are checked against SHA-256 hashes before conversion.

```sh
python -m pip install h5py
python beams/metrology/prepare.py --fetch
python reproduce.py --study beams --rebuild-fields
```

The sequence uses [layout.py](layout.py) for arm maps and operating points, [extract.py](extract.py) for carrier and sideband solves, and [threshold.py](threshold.py) for the static laser limit. The propagator is in [spatial.py](spatial.py), the unequal surfaces in [asymmetric.py](asymmetric.py), the adjoint pressure calculation in [fields.py](fields.py) and elasticity in [finite.py](finite.py). A smaller check after preparing the maps is

```sh
python beams/layout.py med C5
python beams/extract.py med 3 C5
python beams/threshold.py C5 cone17
python beams/aperture.py C5 Gauss cone17 O12_c Tao H7
```

The last command crops the reflective radius to 170 mm without rescaling the original sag. Its six `*_stop.csv` outputs appear in `beams/fields/`. Compare with the [published C5 crop](../results/C5_stop.csv). Opposing 3 nrad gives 304.9 W in the original C5 design with the final quadratic trim. Without that trim the demand reaches 395.5 W. Both numbers are in [C5_med_dc.csv](fields/C5_med_dc.csv), tags `AB` and `noTrim`. The static power crossing does not predict the performance of a control servo.

## Rebuild the external calibration

The release contains [reference.npz](reference.npz). This optional test recreates it under `replay/calibration/` from the published A♯ study, a LIGO frequency grid, LALSimulation waveforms and a seeded sky average. It verifies all arrays against the archived copy.

```sh
python -m pip install PyMuPDF==2.2 lalsuite==8.0.2
python beams/calibrate.py --fetch
```

The extraction uses exact vector paths from a specific PDF. If the arXiv URL changes version, use the matching file as `replay/calibration/baseline.pdf` and the published text data as `replay/calibration/v2.txt`. The expected hashes are in [calibrate.py](calibrate.py). The separate [weights.py](weights.py) diagnostic prints approximate input and end thermal partitions for GWINC 0.6.2 models. It is optional and does not change the fixed weights used by the comparison.

## Recreate the C5 candidate

```sh
python beams/optimize.py
```

This reruns the last local search from [C3](designs/C3.npz), including the archived subset of acoustic mode windows in [physical](designs/physical/). It writes `beams/designs/candidate.npz` and `candidate_log.csv`. Compare the two sag arrays `h` and `hE` against [C5](designs/C5.npz) and the final score against [C5_log.csv](designs/C5_log.csv). C5 was selected with an approximate search cost. The published comparison then solves the actual fields from its fixed surfaces. Different linear algebra libraries may orient a nearly degenerate basis differently. The saved physical prescription is the reference for the results.

To evaluate a new result, substitute the candidate for `C5.npz` in a disposable checkout before rebuilding fields. The built-in regression checks expect the published C5, so for a new shape inspect the generated `fields/C5_range.csv` and `fields/firm.csv` directly after `score.py` and `evaluate.py`. The selected acoustic windows, a static tilt sweep and a carrier held on resonance cannot establish operability at megawatt power.
