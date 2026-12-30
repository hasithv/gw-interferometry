# From the blog figures to the calculations

[Blog post](https://hasithv.github.io/posts/gw-detector-broadband/) · [Zoo Broadband PDF](reports/broadband.pdf) · [Beam PDF](reports/beams.pdf) · [Data definitions](DATA.md)

Figure numbers below refer to the post. Each manuscript numbers its own figures independently. To check the main examples without rerunning the searches, install the [dependencies](README.md#reproduce-locally) and run these commands from the repository root.

```sh
python reference_checks.py
python broadband/example.py 0.15
```

The [checks](reference_checks.py) solve the fixed-mirror optical paths, evaluate the reduced spring and compare selected published numbers. The [example](broadband/example.py) independently rebuilds and scores three optical configurations. For a complete offline replay, run `python reproduce.py` followed by `python reference_checks.py --replay`. The [study guides](broadband/README.md) describe optional FINESSE checks and [rebuilding the beam fields](beams/README.md#rebuild-the-fields).

## Zoo Broadband

Use the [15-page manuscript](reports/broadband.pdf) for the derivation. For the M6 experiments use the [two-pump deck](broadband/inputs/two-pump.kat). The symbol $B(f)$ means a filter return. The row named `B` in the **controlled** study is a different operating point with a split pump.

| Post figure or question | Where to read | What to inspect |
|---|---|---|
| 1–2. Dark output and measured Hanford noise | §§1–2, pp. 1–2, strain calibration | The Michelson is illustrative. The [Hanford measurement](https://dcc.ligo.org/LIGO-G2100674/public) provides context. Neither study fits this measurement. |
| 3. Which detector is this? | §1, Fig. 1 | [Component list](broadband/inputs/two-pump.kat). The search file [Type 5 sol00](broadband/inputs/sol00.kat) is tested separately in §6. |
| 4. Why does 7% matter? | §2, pp. 2–3, Fig. 2 | In [free.csv](results/free.csv), compare `base` with `R07`. Add the complex `d` and `m` columns before taking the magnitude. See [clamped response](broadband/study.py) and [calibration](broadband/run.py). |
| 5–7. Arm reduction, repeated visits and decay | §§3–3.2, pp. 3–5, Figs. 3–5 | [study.py](broadband/study.py) computes the widths and optical pole. [predictions.csv](results/predictions.csv) lists $W$, $\gamma$, $J$, carrier phase, port phase and mixing. Angles here are radians. Deck angles are degrees. |
| What changes once the filter is connected? | §§3.3–3.4, pp. 6–7 | Compare [explicit paths](broadband/two_pump_paths.py) with [the scattering matrix](broadband/wave.py). The checks drive M6 and the squeezed port separately at 101 frequencies. [spring.py](broadband/spring.py) adds the two sidebands. |
| 8. How to repair 15% | §4, pp. 7–10, Table 1 and Fig. 6 left | [study.fix](broadband/study.py) computes the setting. [repairs.py](broadband/repairs.py) isolates individual conditions. [alternative.py](broadband/alternative.py) solves for the mechanical pole with comparable freedom. |
| 9. Sweep and failures | §4.4, Fig. 7 | In [free.csv](results/free.csv), `r317000x` changes only the coating, `r317000` repairs it and `omit…` removes one correction. Try `python broadband/example.py 0.999` for a failure. |
| 10. Removal | §5, pp. 11–12, Fig. 6 right | [remove.py](broadband/remove.py) changes the arm phases as well as the transmissions. Compare `drop`, `noaxes`, `dark`, `dc` in order. See [free spectra](results/free-spectra.csv) for the starting and final curves. |
| Does it transfer to the larger search design? | §6, p. 12 | [transfer.py](broadband/transfer.py) and [transfer.csv](results/transfer.csv). Compare `original`, `3bare`, `3corner`, `3matched`, then `unmatchedCut` and `cut`. |
| 11–12. Seven mirrors, free and controlled | §7, pp. 12–14, Figs. 8–9 | [P7b](broadband/inputs/P7b.kat) is a separate redesign. For the upper panel compare `P7b` to `base` in [free spectra](results/free-spectra.csv). For the lower panel compare `P7b_total` to `B_total` in [controlled spectra](results/controlled-spectra.csv). [Controlled means](results/controlled.csv) cover 301 log-spaced samples from 30 to 5,000 Hz. |

### Reading the 15% test

All broadband ASDs here use $10^{-25}/\sqrt{\mathrm{Hz}}$. **One noise input and the total are different observables.** At 7%, the amplified input's residual goes from 0.772 to 4.397. Including the orthogonal input and independent vacuum terms gives 2.602 to 5.055. The calibration includes gravitational-wave response.

For 15%, the following are separate experiments in [free.csv](results/free.csv). Multiply `maxQ` and `maxH` by 100 for percentages. The full run scores these rows over 2,401 frequencies. The quick example and the portable plot CSV use 301 points.

| Row | Constraint | 30 Hz ASD | Largest ASD change |
|---|---|---:|---:|
| `bare` | Coating alone | 69.509 | 2,571% |
| `pole` | Match the complex mechanical pole with M6 and BS1 | 3.273 | 25.77% |
| `W` | Match the optical pole with M6 and BS1 | 3.655 | 40.44% |
| `W_J` | Also reset coupling | 3.863 | 48.45% |
| `W_J_return` | Also rotate the return | 3.192 | 22.65% |
| `W_J_phases` | Correct all external phases with M2 fixed | 2.628 | 1.00% |
| `joint` | Match optical pole, coupling, phases and arm mixing | 2.603 | 0.02882% |
| `spring_independent` | Independently match mechanical pole, coupling, phases and arm mixing | 2.603 | 0.02818% |

The optical rule gives a constructive way to calculate the settings. The last row shows why the evidence cannot establish that targeting the optical pole is uniquely necessary. Holding the loss parameters fixed suffices here. The carrier overlap changes when BS1 and M2 move, so recalculate $J$ at the trial setting before scaling the pumps. The check deliberately tries scaling by bandwidth alone and verifies that it leaves only 74.55% of the required coupling.

## Asymmetric beams

The [8-page manuscript](reports/beams.pdf) uses a separate detector and noise budget. [Beam spectra](results/beam-spectra.csv) use unscaled strain per square root Hz. Multiply by $10^{24}$ to read the numerical axes in the beam report. The range uses 3–6,000 Hz.

| Post figure | Where to read | What to inspect |
|---|---|---|
| 13. Spots and area table | §§1–3 and §4.1, Table 1 | [C5 intensities](beams/fields/C5_med_shape.csv), [Gaussian intensities](beams/fields/Gauss_med_shape.csv) and [comparison.csv](results/comparison.csv). The spot sizes use ideal fields. The noise and range columns use opposing 3 nrad tilts and a 1 MW target. |
| 14. Common laser ceiling | §§4.2–4.3, Figs. 3–4 | [firm.csv](results/firm.csv) and the `_firm` curves. `Opt` is the optimistic Gaussian proxy, `cone17` the reconstructed cone and `O12_c` a reoptimized ring. The reference suspension term is `sus` in [reference.npz](beams/reference.npz). |
| 15. Static tilt tolerance | §2, Fig. 2 and §5.1 | [C5](beams/fields/C5_tilt.csv), [cone](beams/fields/cone17_tilt.csv), [Gaussian](beams/fields/Gauss_tilt.csv) and [scaled ring](beams/fields/Tao_tilt.csv). The report's comparison curve uses the [12-term ring](beams/fields/O12_c_tilt.csv). Compare `need` to 340 W at fixed recycling. |

The three comparisons answer different questions. The 1 MW target holds the 1 nrad tune and caps laser demand. The cone reaches only 0.480 MW at 3 nrad. The [equal-power comparison](results/equal.csv) holds everyone at 0.50 MW. The common-ceiling comparison chooses one sustainable arm power per design across the three tilt cases. At that ceiling the cone has lower strain noise at 30 Hz, while C5 is lower above the crossing near 36.4 Hz through 300 Hz. A static laser margin leaves the angular control question open.
