# AMS-553-Project

Simulating large-field Daily Fantasy Sports (DFS) contests and building lineups with upside CVaR. The project reproduces the top-heavy, single-entry method of Haugh & Singal (2019), *How to Play Fantasy Sports Strategically (and Win)*, and tests three extensions:

1. Candidate lineups from a **mean–upside-CVaR** objective
2. **Importance sampling** to choose among candidates
3. **Right-skewed (lognormal)** player scores in place of normal ones

The final report is [report/report.pdf](report/report.pdf). The source paper and our proposal are in [docs/](docs/).

## Reproducing the report

```bash
pip install -r requirements.txt

python run_methods.py                       # steps 1-3, lognormal scores -> results_lognormal/  (~4 min)
python run_methods.py --scores normal       # steps 1-3, normal scores    -> results_normal/     (~4 min)
python run_experiments.py                   # step 4, lognormal scores                           (~11 min)
python run_experiments.py --scores normal   # step 4, normal scores                              (~11 min)
python make_report_figures.py               # Figure 1 -> report/figures/

cd report && latexmk -pdf report.tex        # build the report
```

Optional runs:
- `run_methods.py --exact-check` runs the slow exact MILP behind Table 1 (about 12 minutes).
- `run_methods.py --is-pilot` reruns the pilot that chose the importance-sampling settings.
- `--quick` on either script does a smoke test.
- `--payout mme2017` (both scripts) replaces our power-law payout table with the real 2017 Millionaire Maker table, rescaled by percentile (Section 5.4). Output goes to `results_<scores>_mme/`.
- `--opponents 100000` (both scripts) changes the field size. Output goes to a folder ending in `_100k`. With 100,000 opponents a full run takes about 2.5 hours per score model (40 min for `run_methods.py`, 1.9 h for `run_experiments.py`).

No commercial solver is needed: the lineup MILPs use `scipy.optimize.milp` (HiGHS).

## Code

| Module | What it does | Report section |
|---|---|---|
| [src/dfs/slate.py](src/dfs/slate.py) | Synthetic 8-team, 80-player DraftKings-style slate; position-pair correlation matrix | 2.1 |
| [src/dfs/outcomes.py](src/dfs/outcomes.py) | Gaussian copula with lognormal (default) or normal marginals | 2.1 |
| [src/dfs/field.py](src/dfs/field.py) | The paper's Algorithm 1 opponent field: Dirichlet ownership, QB stacking, salary accept/reject | 2.2 |
| [src/dfs/contest.py](src/dfs/contest.py) | Payout tables (our power-law table and the real 2017 Millionaire Maker table); ranking with tie-splitting | 2.3, 5.4 |
| [src/dfs/optimize.py](src/dfs/optimize.py) | MILP lineup template (roster rules and salary cap) | 3 |
| [src/dfs/methods.py](src/dfs/methods.py) | Mean–variance candidates (the paper) and mean–upside-CVaR candidates (ascent and exact MILP) | 3 |
| [src/dfs/importance.py](src/dfs/importance.py) | Defensive-mixture importance sampling for selection | 4 |
| [run_methods.py](run_methods.py) | Steps 1–3: generation scenarios, both candidate sets, crude-MC and IS selection, 40,000-contest check run | 3–4 |
| [run_experiments.py](run_experiments.py) | Step 4: out-of-sample test and repeated selection | 5 |
| [make_report_figures.py](make_report_figures.py) | Figure 1 | 5.2 |

All defaults live in [src/dfs/config.py](src/dfs/config.py). Each stage has its own random seed, so construction, selection and evaluation never share random numbers.

## Outputs

Each run writes to its own folder, named by score model, payout table and field size:

| Folder | Scores | Payout table | Opponents |
|---|---|---|---|
| `results_lognormal/` | lognormal | power law (first place 10% of the pool) | 10,000 |
| `results_normal/` | normal | power law | 10,000 |
| `results_lognormal_mme/`, `results_normal_mme/` | lognormal, normal | real 2017 Millionaire Maker | 10,000 |
| `results_lognormal_mme_100k/`, `results_normal_mme_100k/` | lognormal, normal | real 2017 Millionaire Maker | 100,000 |

Every folder has the same files:

| File | Contents | Report |
|---|---|---|
| `candidates.csv` | Every candidate (method, λ): objective, crude and IS payout estimates, check-run payout, variance reduction | Table 2 |
| `selection.csv` | λ chosen by each method and estimator | Section 4 |
| `checks.csv` | Pass/fail model and estimator checks | Sections 3–4 |
| `is_pilot.csv` | Pilot that chose the IS shift (lognormal only) | Section 4 |
| `test_strategies.csv`, `test_paired.csv`, `test_candidates.csv` | Out-of-sample test: per strategy, paired comparisons (Holm), per candidate | Table 3 |
| `repeated_summary.csv`, `repeated_picks.csv` | Repeated selection: summary and every pick | Table 4, Figure 1 |
| `run_info.json`, `experiments_info.json`, `*log.txt` | Settings, field statistics and run logs | |
