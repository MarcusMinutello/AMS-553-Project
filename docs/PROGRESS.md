# Final-report progress tracker

**Deadline:** final report due **Wednesday, Dec 9, 5:00 PM**, emailed to the instructor (PDF preferred). At least 4 pages and at most about 8; it must open with a summary of the problem and the results.

**Status key:** ✅ done · 🔄 in progress · ⬜ not started

## Decisions already made

| Decision | Choice |
|---|---|
| Opponent field | The paper's Algorithm 1 only (no sharks), **10,000 opponents** in every experiment |
| Selection criterion | **Expected payout** (as in the paper). Upside CVaR is used only to *build* candidates |
| Name of our objective | **Mean–upside-CVaR** (CVaR normally means the *worst* outcomes; ours averages the best) |
| Report format | LaTeX in `report/`, compiled to PDF |
| Out of scope | Multi-entry portfolios (the paper's Algorithms 6–7); 100,000-opponent runs |

## Plan and status

| Step | What | Status |
|---|---|---|
| 0 | Paper's field by default; option for **normal** player scores (same means, SDs, correlations) | 🔄 field done (`run_methods.py` turns sharks off); normal option ⬜ |
| 1 | **Paper's method:** mean–variance candidates over λ = 0, 0.01, …, 0.20; best λ by Monte Carlo expected payout | ✅ |
| 2 | **Extension (i):** mean–upside-CVaR candidates over λ = 0, 0.1, …, 1.0 | ✅ |
| 3 | **Extension (ii):** importance sampling to estimate expected payout when picking the best λ | ✅ |
| 4 | Experiments: out-of-sample comparison, does IS pick better, normal vs. lognormal | ⬜ |
| 5 | Report | 🔄 summary and sections 1–4 drafted |

## Done

### Steps 1–2: candidate lineups (`src/dfs/methods.py`, `run_methods.py`, results in `results_methods/`)

- **Paper's method** (Haugh & Singal, Algorithm 4): maximize mean + λ(variance − 2 × covariance with G), where G is the top-0.1% field score.
  - Solved exactly by rewriting each product of two players as a linear constraint (312 correlated pairs), in under a second per λ.
  - 21 values of λ give 9 distinct lineups.
- **Mean–upside-CVaR:** maximize (1 − λ) × mean + λ × average of the best 5% of (score − G), over 1,000 scenarios.
  - The exact solver can't prove optimality in 4 minutes, so we use a multi-start ascent (about 2 s per λ).
  - At 1,000 scenarios it matched or beat the exact solver's best answer at λ = 0.3, 0.6 and 1.0.
  - 11 values of λ give 3 distinct lineups, and the max-projection lineup for every λ ≤ 0.6.
- **Checks (6/6 pass):**
  - means match projections
  - covariance matches simulation
  - λ = 0 gives max projection in both methods
  - each optimum beats all ~10,000 field lineups on its own objective
- **Selection-contest results** (5,000 contests, crude Monte Carlo; these are biased upward because the same contests chose λ):

  | Method | λ chosen | ROI |
  |---|---|---|
  | Paper | 0.05 | +314% |
  | Ours | 0 (= max projection) | +311% |

  The difference is $0.03 per $1 (SE $0.76): not significant.

### Step 3: importance sampling for selection (`src/dfs/importance.py`, `run_methods.py`)

- **Estimator:** each candidate's expected payout, estimated from importance-sampled player scores on the same 50 selection fields as crude Monte Carlo, with the same number of draws (5,000).
- **Proposal:** a "defensive mixture".
  - 20% of draws come from the untilted model. The rest are split across the candidates, each shifted 2 SDs toward weeks where *that candidate's players beat the field's average players*.
  - Each draw is weighted by nominal density ÷ mixture density. That's unbiased for every candidate at once, and weights are capped at 5.
  - Opponent fields aren't tilted (opponents pick before the games), so the same fields are reused.
- **Settings chosen by a pilot** (`--is-pilot`, own random seed, saved in `results_methods/is_pilot.csv`):
  - Shifting toward "our players minus the field" beat "our players only" in every pairing.
  - Tilt sizes 1.5–2.5 performed about the same. t = 2.0 keeps a 52% effective sample size, against 39% for t = 2.5.
- **Results** (full run, `results_methods/candidates.csv`):
  - Variance reduction for **every** candidate: median **2.8×**, range 1.3× to 6.6×.
  - These figures compare against the crude SE implied by a 40,000-contest run. Crude SEs from only 50 fields understate the uncertainty, because payouts are driven by rare big wins.
  - Effective sample size: 52% of draws.
- **Checks (3 new, all pass; 9/9 overall):**
  - IS weights average 1 (1.017, SE 0.012).
  - IS estimates match a 40,000-contest crude run: largest |z| = 2.07 over 11 lineups.
  - Crude estimates also match: largest |z| = 2.60 using the large run's SE. With their own 50-field SE it would be 3.98, which is why crude SEs aren't used for the comparison.
- **λ chosen:**

  | Strategy | λ | Estimate | True payout (40,000 contests) |
  |---|---|---|---|
  | Paper (crude MC) | 0.05 | $4.14 (SE 0.52) | $4.10 |
  | Paper + IS | 0.05 | $4.52 (SE 0.35) | $4.10 |
  | Ours (crude MC) | 0 = max projection | $4.11 (SE 0.57) | $3.58 |
  | Ours + IS | 0 = max projection | $3.74 (SE 0.20) | $3.58 |

  - In this run, both estimators picked each method's truly best candidate. Whether IS picks better *more often* needs repeated selections (Step 4, experiment B).
  - Early hint: the paper's λ = 0.05 lineup ($4.10) beats max projection ($3.58) in the large run. Step 4's out-of-sample test will check whether that difference is significant.

### Report (`report/report.tex` → `report/report.pdf`, 7 pages so far)

- Summary, 1 Introduction, 2 Simulation model (slate, player scores, opponents, payouts, design, validation), 3 Lineup construction (both methods, the ascent proof, Table 1, checks).
- 4 Importance sampling for selection: estimator, shift direction, defensive mixture and its weight bound, pilot tuning, results, Table 2 (all 11 candidates: crude vs IS vs the 40,000-contest check run), the crude-SE caution, and which λ is chosen.
  - Two extra numbers computed for it: across the 11 candidates, IS estimates are closer to the check run (RMSE $0.33 vs $0.57) and rank them more like it (Spearman 0.90 vs 0.68).
- Red **[TO DO]** markers show everything still to fill in.

### Earlier work still used

- Simulator check: a typical field lineup returns −16.2% (95% CI −19.4% to −13.1%) against the theoretical −15% (`results_nosharks/`).
- Importance sampling for a single lineup's tail probability: 6× to 21× variance reduction (`results/is_*.csv`).

## Still to do

### Step 0 (remaining)
- ⬜ Normal player-score option (X = μ + σZ), so extension (iii) can be tested.

### Step 4: experiments
- ⬜ **A. Main comparison** on 2,000 new test contests (200 fields × 10 draws), for both lognormal and normal player scores:

  | Strategy | Candidates | Selection |
  |---|---|---|
  | Paper | mean–variance | crude MC |
  | + upside-CVaR | mean–upside-CVaR | crude MC |
  | + IS | mean–variance | IS |
  | Ours | mean–upside-CVaR | IS |
  | Benchmark | max projection | — |
  | Benchmark | typical field lineup | — |

  Report ROI, cash, top-1% and top-0.1% rates; paired tests against the paper and against max projection, clustered by field, with a Holm correction.
- ⬜ **B. Does IS pick better lineups?** Repeat selection about 50 times at equal budgets (500 / 1,000 / 2,000 draws). Measure how often each estimator picks the truly best candidate, and its average shortfall.
- ⬜ **C. Skewness:** does upside-CVaR's advantage (if any) appear only with lognormal scores?
- ⬜ Optional sensitivity check: α = 0.99 for mean–upside-CVaR.

### Step 5: report
- ✅ Section 4: importance sampling for selection (one red TO DO left: experiment B results)
- ⬜ Section 5: results (one main table, one or two figures)
- ⬜ Section 6: conclusions and limitations
- ⬜ Fill in the summary's results; re-confirm the −16.2% check with the final run
- ⬜ Keep it at **8 pages or fewer**. Already 7 pages with Sections 5–6 still empty, so expect to trim Sections 2–4
- ⬜ Email the PDF before **Dec 9, 5:00 PM**

## Schedule

| Day | Work |
|---|---|
| Sun, Dec 6 | ✅ Steps 1–3, report draft (summary, sections 1–3) |
| Mon, Dec 7 | Normal option; Step 4 runs (Section 4 of the report ✅ done early) |
| Tue, Dec 8 | Step 4 runs and figures; Sections 4–6 |
| Wed, Dec 9 | Final edits; submit before 5 PM |
