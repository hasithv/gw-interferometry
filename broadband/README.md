# Reproduce Zoo Broadband

[Manuscript](../reports/broadband.pdf) · [Reference results](../results/free.csv) · [Code and data guide](../DATA.md)

Run commands from the repository root after installing the [dependencies](../requirements.txt). Use the main scripts directly, since their imports assume the corresponding study directory is on the Python search path.

## Start with one edit

```sh
python broadband/example.py 0.15
python broadband/example.py 0.999
```

Each invocation prints the changed settings and writes `example-reference.kat`, `example-changed.kat` and `example-repaired.kat` in `broadband/build/`. Rerunning replaces these three files. The argument is a **power fraction**. To keep the loss fixed, the M6 transmission in the FINESSE deck is $1-5\times10^{-6}-R_6$.

| Reflectivity | Original 30 Hz ASD | Coating alone | Joint repair | Maximum repair error |
|---|---:|---:|---:|---:|
| 15% | 2.6023 | 69.5091 | 2.6031 | 0.02882% |
| 99.9% | 2.6023 | 10721.78 | 6.7071 | 157.74% |

The last column measures the largest absolute fractional quantum ASD change in the band. Signal error uses the complex gravitational-wave transfer, retaining phase. The example scans 301 frequencies. The main run uses 2,401 points on selected cases.

## Recreate the paper tables and graphics

```sh
python reproduce.py --study broadband
```

This runs [run.py](run.py) with `--full --stability`, then [transfer.py](transfer.py) and the plot exporter. It compares to saved numerical checkpoints in [reference](reference/), verifies the calibrated noise sum, reconstructs P7b from its settings, checks resource ceilings and tests nominal poles. You can inspect the intermediate inputs and spectra in `broadband/build/`. Fresh tables and PNGs are in `replay/`.

| Experiment | Read these functions | How to find it in the output |
|---|---|---|
| Follow one fluctuation from the squeezed port | [wave.py](wave.py) `Net.detection`, [mode.py](mode.py) `numbers`, [study.py](study.py) `clamped` | `free.csv` rows `base`, `R07` and `bare`. Add the direct and motion phasors before taking the magnitude. |
| Change M6 while preserving the reduced module | [study.py](study.py) `features` and `fix` | `predictions.csv` and `free.csv` share row names. Compare `W`, `W_J`, `W_J_phases` and `joint`. |
| Match the mechanical resonance | [spring.py](spring.py), [repairs.py](repairs.py), [alternative.py](alternative.py) | Compare `pole`, `m2`, `splitters`, `bs2`, `m8` and the stronger `spring_independent` control. `K30` matches complex rigidity at one frequency. |
| Remove M6 | [remove.py](remove.py) `solve6` and `dcfix`, [construct.py](construct.py) `dc` | `drop` deletes it, `noaxes` changes the arm optics, `dark` also rotates squeeze and reference, `dc` also restores the readout carrier. See section 5 of the manuscript. |
| Transfer back to the 48-mass search layout | [transfer.py](transfer.py) `design`, `removed`, `extension` | [transfer.csv](../results/transfer.csv) includes bare, partial and matched changes, pair removal, relocation and delay trims. |
| Compare controlled layouts | [seven.py](seven.py), [closed.py](closed.py), [suite.py](suite.py), [stability.py](stability.py) | [controlled.csv](../results/controlled.csv) and [component spectra](../results/controlled-spectra.csv). Compare `total` with `total_raw`, `total_fractional` and `total_mismatch`. |

**What the prediction is.** The inverse selects the optics without a fit to the target spectrum. The script writes each deck and a one-coordinate mechanical forecast at 30 Hz before the full solve. The forecast keeps the full optical network. Deck hashes check that it tests the same settings. This ordering demonstrates the algorithm and does not constitute prospective preregistration.

**What the control is.** Free optical curves can describe an unstable plant. In the separate controlled tests a local damping loop is joined by common and differential feedback. The calibrated science channel uses recorded commands. A descriptor approximation supplies candidate roots, the delayed plant refines two leading branches and a normalized determinant winding supplies another check. These are checks on the nominal linear model. Stability under every calibration perturbation and passive stability are outside the result.

## Independent optical check

Use a FINESSE **2** executable called `kat` on PATH or set the `KAT` environment variable to an absolute path. The reference validation used 2.3.1. FINESSE 3 uses a different interface. With a compatible executable installed, run

```sh
python reproduce.py --study broadband --kat
```

This replaces the free-spectrum calculation with FINESSE for the main trials and checks the Python model against FINESSE in the transfer tests. Feedback, spring roots, clamped fields and classical budgets still use Python. The `.kat` files alone do not encode the controllers. FINESSE output is cached by deck text under `broadband/build/cache/`. Use a fresh checkout when changing simulator versions. For a single scan, run `kat broadband/build/example-repaired.kat` after the example. Form strain ASD from the magnitude of `nodeFinalDet` divided by the magnitude of `poutf1 - poutf2`.

## Search for a seven-mirror setting

```sh
python broadband/optimize.py
```

This replays the local P7 to P7b refinement. It reads [P7.json](inputs/P7.json), generates a dark carrier and chooses a common squeeze angle for each optical trial. The optimizer works on a reduced grid. Its two printed means therefore differ from the final 301-point scores. Compare `broadband/build/P7b.json` with [the published settings](inputs/P7b.json). The validation command deliberately reconstructs the saved prescription, leaving results independent of the local optimizer. To test a changed prescription in a scratch copy, use `seven.make(**settings)` and `seven.build(deck)` followed by `stability.check(loop, True)` and `loop.spectrum(suite.F, loop.paths(suite.F))`. The optimization itself is not a stability check.

No output claims a hardware sensitivity record, a minimum possible mirror count or a previously unknown optical interaction.
