# separatrix-basin-mismatch

Code, data and manuscript for

> A. Tozar, *Wrong-well rates of a symmetric one-parameter integrator family: separatrix tracing, an O(h^2) coefficient with remainder, and parameter selection* (manuscript in `paper/`).

For the damped double-well oscillator `x'' + c x' + V'(x) = 0`, `V = x^4/4 - x^2/2 - eps*x`, we study the fraction `M_h` of initial conditions in `[-R,R]^2` that a one-step integrator sends to a different well than the exact flow. The integrators form a symmetric one-parameter family between the implicit midpoint rule (`theta = 0`) and the discrete-gradient / average-vector-field method (`theta = 1`). Instead of sampling a basin map, the code traces the stable manifold of the saddle for the flow and, by backward iteration of the exactly invertible scheme, for the map, and computes `M_h` as the exclusive-or length of the two label functions on straight sections. The paper proves `M_h = h^2 K_R(theta) + O(h^4)` under a transversality condition, and studies the minimisers of `K_R`.

## Layout

| Path | Content |
|---|---|
| `basin_trace.py` | library: model, scheme, continuous and discrete separatrix tracing, section XOR, Monte Carlo reference |
| `run_study.py`, `parallel.py` | 660-cell study driver with the acceptance checks C1-C7 (see `SPEC.md`) |
| `report_study.py`, `build_publication_tables.py` | reports; merge of baseline and follow-up runs into the two publication tables |
| `SPEC.md` | locked algorithm, study matrix, acceptance checks, claims policy |
| `theory/` | leading-order coefficient `K_R`, weighted medians, frozen predictions, derivation notes (`DERIVATION.md`), follow-up tools |
| `theory_proofs/` | symbolic and numerical checks of the proofs in the paper (Lemma 1, Theorem 3, remainder, returning arms, transversality) |
| `results/` | all result CSVs used in the paper (see table below) |
| `paper/` | LaTeX source, bibliography, figures, tables, the scripts that make them, compiled `main.pdf` |
| `tests/smoke.py` | 5-second end-to-end check against values reported in the paper |
| `docs/` | `PROVENANCE.md` (archived predictions) |

## Installation

Python 3 with NumPy, SciPy, pandas, Matplotlib and SymPy (`pip install -r requirements.txt`). Tested with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, Matplotlib 3.11.2, SymPy 1.14.0. Compiling the paper needs a LaTeX distribution with `latexmk`.

```bash
pip install -r requirements.txt
python tests/smoke.py          # expect: ALL PASS
```

## Reproducing the paper

All commands are run from the repository root.

**1. Tables, figures and PDF from the archived CSVs (a few minutes).**

```bash
python paper/scripts/make_tables.py . paper/tables       # seven tables of the study
python paper/scripts/make_tables_v2.py . paper/tables    # fixed-theta, scaling, remainder tables
python paper/scripts/make_figures.py . paper/figures     # six figures (Figure 1 runs three traces, about 1 minute)
cd paper && latexmk -pdf main.tex
```

No number in `paper/tables/*.tex` is typed by hand. `paper/scripts/small_box_limit.py` regenerates `paper/scripts/smallbox.json` (Figure 6).

**2. Proof checks (`theory_proofs/`).**

```bash
python theory_proofs/lemma1_sympy.py        # one-step expansion: differences through h^4 vanish
python theory_proofs/limit_sympy.py         # theta_0 = theta_* for c = 0.15, 0.6
python theory_proofs/identity_sympy.py      # det(F, F'F'F) = -c v^3 v''
python theory_proofs/r_limit_numeric.py     # weighted median -> theta_* as R -> 0, O(R^2)
python theory_proofs/h2_angles.py           # crossing angles with the box (writes results/h2_crossing_angles.csv)
python theory_proofs/remainder_numeric.py   # (M_h - h^2 K)/h^4, about 3 min (writes results/theory_remainder_check.csv)
python theory_proofs/returning_arms_finite_h.py   # about 6 min
python theory_proofs/returning_arms_sobol.py      # about 9 min
```

**3. The full study (hours; optional).**

```bash
python run_study.py --quick       # two low-sample pilot cases
python run_study.py --preflight   # two cases with the SPEC settings
python run_study.py               # 660 cells, results appended to results/study.csv
python -m theory.c4_followup results/study_completed.csv --output results/c4_followup.csv
python build_publication_tables.py
```

`--workers N` sets the number of processes (default: all logical CPUs; `--workers 1` for serial timing); `--case EPS C H THETA R` runs a single cell; `--output FILE` redirects results. Completed rows are skipped when a run is resumed. The frozen study of the paper is `results/study_completed.csv`; running the study again appends to `results/study.csv` and never overwrites it.

## Results files

| File | Content | Used in |
|---|---|---|
| `study_completed.csv` | baseline run, 660 cells, checks C1-C7 | acceptance-check and timing tables |
| `c4_followup.csv`, `c5_followup_p18.csv` | 67-cell resolution and 8-cell sample-size follow-ups | follow-up tables |
| `publication_evidence.csv` | reported value per cell (trace, Sobol, prediction) | trace-vs-Sobol, accuracy and selection figures and tables |
| `publication_theta_grid.csv` | per-group selection (theory vs trace) | selection figure and tables |
| `a2_small_box.csv` | returning-arm decomposition (one case) | returning-arm table |
| `theory_completed*.csv` | prediction-vs-trace comparison of the first protocol | sensitivity checks |
| `theory_remainder_check.csv` | `(M_h - h^2 K)/h^4` at small `h` | remainder table |
| `h2_crossing_angles.csv` | crossing angles of the separatrix with the box, 24 geometries | transversality discussion |
| `returning_arms_finite_h.csv`, `returning_arms_sobol_check.csv` | finite-step optimum in two returning-arm boxes | returning-arm section |

Disagreement fractions are stored as fractions, not percentages. Provenance of the archived predictions and the retrospective/blind distinction: `docs/PROVENANCE.md`.

## Scope

One degree of freedom, two tilts (`eps in {0, 0.1}`), uniform initial data on squares, and one integrator family. See the Discussion of the paper for what is not covered and what is proved versus tested numerically.

## License and citation

Code: MIT (`LICENSE`). Paper text, figures and result CSVs: CC BY 4.0 unless a journal requires otherwise. Citation metadata: `CITATION.cff`. A Zenodo DOI will be added on acceptance.
