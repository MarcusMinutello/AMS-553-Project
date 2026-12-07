# AMS-553-Project

Simulating large-field Daily Fantasy Sports (DFS) contests and building lineups with upside CVaR. The project reproduces the top-heavy, single-entry method of Haugh & Singal (2019), *How to Play Fantasy Sports Strategically (and Win)*, and tests three extensions:

1. Candidate lineups from a **mean–upside-CVaR** objective
2. **Importance sampling** to choose among candidates
3. **Right-skewed (lognormal)** player scores in place of normal ones

The final report is [report/report.pdf](report/report.pdf). The source paper and our proposal are in [docs/](docs/).

## Reproducing the report

```bash
pip install -r requirements.txt

python run_methods.py                       # steps 1-3, lognormal scores  -> results_methods/         (~4 min)
python run_methods.py --scores normal       # steps 1-3, normal scores     -> results_methods_normal/  (~4 min)
python run_experiments.py                   # step 4, lognormal scores                                 (~11 min)
python run_experiments.py --scores normal   # step 4, normal scores                                    (~11 min)
python make_report_figures.py               # Figure 1 -> report/figures/

cd report && latexmk -pdf report.tex        # build the report
```

Optional runs:
- `run_methods.py --exact-check` runs the slow exact MILP behind Table 1 (about 12 minutes).
- `run_methods.py --is-pilot` reruns the pilot that chose the importance-sampling settings.
- `--quick` on either script does a smoke test.

No commercial solver is needed: the lineup MILPs use `scipy.optimize.milp` (HiGHS).

## Code

| Module | What it does | Report section |
|---|---|---|
| [src/dfs/slate.py](src/dfs/slate.py) | Synthetic 8-team, 80-player DraftKings-style slate; position-pair correlation matrix | 2.1 |
| [src/dfs/outcomes.py](src/dfs/outcomes.py) | Gaussian copula with lognormal (default) or normal marginals | 2.1 |
| [src/dfs/field.py](src/dfs/field.py) | The paper's Algorithm 1 opponent field: Dirichlet ownership, QB stacking, salary accept/reject | 2.2 |
| [src/dfs/contest.py](src/dfs/contest.py) | Top-heavy payout table; ranking with tie-splitting | 2.3 |
| [src/dfs/optimize.py](src/dfs/optimize.py) | MILP lineup template (roster rules and salary cap) | 3 |
| [src/dfs/methods.py](src/dfs/methods.py) | Mean–variance candidates (the paper) and mean–upside-CVaR candidates (ascent and exact MILP) | 3 |
| [src/dfs/importance.py](src/dfs/importance.py) | Defensive-mixture importance sampling for selection | 4 |
| [run_methods.py](run_methods.py) | Steps 1–3: generation scenarios, both candidate sets, crude-MC and IS selection, 40,000-contest check run | 3–4 |
| [run_experiments.py](run_experiments.py) | Step 4: out-of-sample test and repeated selection | 5 |
| [make_report_figures.py](make_report_figures.py) | Figure 1 | 5.2 |

All defaults live in [src/dfs/config.py](src/dfs/config.py). Each stage has its own random seed, so construction, selection and evaluation never share random numbers.

## Outputs

`results_methods/` holds the lognormal-score results. `results_methods_normal/` has the same files for normal scores.

| File | Contents | Report |
|---|---|---|
| `candidates.csv` | Every candidate (method, λ): objective, crude and IS payout estimates, check-run payout, variance reduction | Table 2 |
| `selection.csv` | λ chosen by each method and estimator | Section 4 |
| `checks.csv` | Pass/fail model and estimator checks | Sections 3–4 |
| `is_pilot.csv` | Pilot that chose the IS shift (lognormal only) | Section 4 |
| `test_strategies.csv`, `test_paired.csv`, `test_candidates.csv` | Out-of-sample test: per strategy, paired comparisons (Holm), per candidate | Table 3 |
| `repeated_summary.csv`, `repeated_picks.csv` | Repeated selection: summary and every pick | Table 4, Figure 1 |
| `run_info.json`, `experiments_info.json`, `*log.txt` | Settings, field statistics and run logs | |
