# Final-report progress tracker

**Deadline:** final report due **Wednesday, Dec 9, 5:00 PM**, emailed to the instructor (PDF preferred). At least 4 pages; the team decided (Dec 7) to stay under 10; it must open with a summary of the problem and the results.

**Status key:** ✅ done · 🔄 in progress · ⬜ not started

## Decisions already made

| Decision | Choice |
|---|---|
| Opponent field | The paper's Algorithm 1 only (no sharks), **10,000 opponents** in every experiment |
| Selection criterion | **Expected payout** (as in the paper). Upside CVaR is used only to *build* candidates |
| Name of our objective | **Mean–upside-CVaR** (CVaR normally means the *worst* outcomes; ours averages the best) |
| Report format | LaTeX in `report/`, compiled to PDF |
| Out of scope | Multi-entry portfolios (the paper's Algorithms 6–7) |

## Plan and status

| Step | What | Status |
|---|---|---|
| 0 | Paper's field by default; option for **normal** player scores (same means, SDs, correlations) | ✅ `--scores normal` in `run_methods.py` and `run_experiments.py` |
| 1 | **Paper's method:** mean–variance candidates over λ = 0, 0.01, …, 0.20; best λ by Monte Carlo expected payout | ✅ |
| 2 | **Extension (i):** mean–upside-CVaR candidates over λ = 0, 0.1, …, 1.0 | ✅ |
| 3 | **Extension (ii):** importance sampling to estimate expected payout when picking the best λ | ✅ |
| 4 | Experiments: out-of-sample comparison, does IS pick better, normal vs. lognormal | ✅ (optional α = 0.99 check not done) |
| 5 | Report | 🔄 full draft, 9 pages, no TO DO markers left; final read-through pending |

## Done

### Steps 1–2: candidate lineups (`src/dfs/methods.py`, `run_methods.py`, results in `results_lognormal/`)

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
- **Settings chosen by a pilot** (`--is-pilot`, own random seed, saved in `results_lognormal/is_pilot.csv`):
  - Shifting toward "our players minus the field" beat "our players only" in every pairing.
  - Tilt sizes 1.5–2.5 performed about the same. t = 2.0 keeps a 52% effective sample size, against 39% for t = 2.5.
- **Results** (full run, `results_lognormal/candidates.csv`):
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

### Report (`report/report.tex` → `report/report.pdf`, 9 pages, complete draft)

- Summary, 1 Introduction, 2 Simulation model (slate, player scores, opponents, payouts, design, validation), 3 Lineup construction (both methods, the ascent proof, Table 1, checks).
- 4 Importance sampling for selection: estimator, shift direction, defensive mixture and its weight bound, pilot tuning, results, Table 2 (all 11 candidates: crude vs IS vs the 40,000-contest check run), the crude-SE caution, and which λ is chosen.
  - Two extra numbers computed for it: across the 11 candidates, IS estimates are closer to the check run (RMSE $0.33 vs $0.57) and rank them more like it (Spearman 0.90 vs 0.68).
- Red **[TO DO]** markers show everything still to fill in.

### Step 0 (rest): normal player scores

- `OutcomeModel(..., marginal="normal")`: X = μ + σZ with the same means, SDs and correlations, and the same random numbers Z as the lognormal model.
- `python run_methods.py --scores normal` writes steps 1–3 to `results_normal/` (9/9 checks pass).
  - 6 distinct mean–variance and 3 mean–upside-CVaR candidates (8 distinct lineups in all).
  - The field's winning score G is lower and steadier: mean 141 (SD 11) against 149 (SD 20) with lognormal scores.
  - IS variance reduction: median 4.8× (2.4×–6.3×).
- The lognormal rerun after this change reproduced `results_lognormal/` exactly.

### Step 4: experiments (`run_experiments.py`; results in `results_lognormal/` and `results_normal/`)

All payouts are per $1 entered.
**A. Out-of-sample test:** 40,000 new contests (400 fields × 100 draws) plus 200 typical field lineups per field. Comparisons are paired, clustered by field, with a Holm correction. Files: `test_strategies.csv`, `test_paired.csv`, `test_candidates.csv`.

| Strategy | Lognormal: λ, payout (ROI) | Normal: λ, payout (ROI) |
|---|---|---|
| Paper (crude MC) | 0.05: $3.84 (+284%) | 0.04: $5.90 (+490%) |
| Paper + IS | 0.05: same lineup | 0.06: $6.23 (+523%) |
| Ours and Ours + IS | 0 = max projection: $3.59 (+259%) | 0 = max projection: $5.30 (+430%) |
| Typical field lineup | $0.855 (−14.5%, CI −15.3% to −13.8%) | $0.852 (−14.8%) |

- **Lognormal:** paper vs max projection +$0.24 (SE 0.23), p = 0.29, **not significant**. IS and crude chose the same lineups.
- **Normal:**
  - Paper + IS vs max projection: +$0.94 (SE 0.34), Holm p = 0.018, **significant**.
  - Paper (crude) vs max projection: +$0.60, p = 0.049, Holm p = 0.099.
  - Paper + IS vs paper: +$0.34, p = 0.27.
- **Typical entry:** consistent with the theoretical −15% (p = 0.26 lognormal, 0.56 normal). This replaces the old −16.2% figure.
- Mean–upside-CVaR never beats max projection: its selected lineup **is** max projection in both score models.

**B. Does IS pick better?** 50 independent repeats of the selection step at budgets of 500 / 1,000 / 2,000 contests. Each pick is scored by its reference payout: 80,000 contests (check run + test run), neither used for selection. Files: `repeated_picks.csv`, `repeated_summary.csv`.

| Paper's method | 500 | 1,000 | 2,000 |
|---|---|---|---|
| Lognormal: P(pick best), crude → IS | 20% → 50% | 38% → 58% | 50% → 70% |
| Lognormal: payout gain from IS | +$0.37 (p < 0.001) | +$0.24 (p = 0.002) | +$0.11 (p = 0.06) |
| Normal: P(pick best), crude → IS | 30% → 28% | 28% → 46% | 32% → 46% |
| Normal: payout gain from IS | +$0.05 (p = 0.64) | +$0.22 (p = 0.008) | +$0.19 (p = 0.008) |

- With lognormal scores, IS at 1,000 contests ($3.75) beats crude MC at 2,000 ($3.70).
- For mean–upside-CVaR the gain is small (+$0.02 to +$0.09; p = 0.04 at best). Its candidates are close in value: max projection $3.58 vs the λ ≥ 0.9 lineup $3.46 (lognormal), so picking the "wrong" one costs little.

**C. Skewness (lognormal vs normal):**
- Mean–upside-CVaR showed no advantage under either score model.
- The paper's method beats max projection by more under normal scores, the assumption it is derived under: +$0.60 to $0.94, against +$0.24 (not significant) with lognormal scores.

### Repository cleanup (Dec 7)

- Removed everything the report doesn't use, all from the presentation-era pipeline:
  - `run_all.py`, `make_figures.py` and `src/dfs/stats.py`
  - the `results/` and `results_nosharks/` folders
  - the "shark" field option, and the single-lineup importance-sampling study
- These remain in git history (commit `1610fe9` and earlier).
- Checks after the cleanup:
  - Steps 1–3 reproduce every CSV byte for byte, under both score models.
  - The quick Step 4 run is identical.
- `run_methods.py` now also records field statistics (acceptance 9.6%, mean projection 89.3, R's smallest eigenvalue 0.115, 312 pairs). The report's field projection was updated from 89.0 to 89.3 to match.
- `README.md` now documents how to reproduce the report.

### Real payout table (Dec 8; report Section 5.4, Table 5)

- **Why:** the team wants the simulation as close to the real contest as possible. Our power-law table gives first place only 10% of the pool.
- **Source:** the full 2017 Millionaire Maker payout table (the season Haugh & Singal played), from FFNation.
  - $20 entry, 321,100 entries, 79,306 places paid.
  - $1M to first, out of a $5,555,555 pool. The rows add up exactly to the pool.
  - DraftKings' own contest pages refuse automated access (403), and no 2025 table could be found.
- **Code:** `--payout mme2017` in both scripts, implemented in `src/dfs/contest.py`.
  - The table is rescaled by percentile: our rank r of N gets the real pool share of real ranks (r−1)M/N to rM/N.
  - With 10,001 entries, first place gets 28% of the pool ($2,391 per $1) and 24.7% of entries are paid.
  - The default (power law) is unchanged, bit for bit.
- **Folders renamed:** `results_methods` → `results_lognormal`, `results_methods_normal` → `results_normal`. New runs go to `results_<scores>_mme[_100k]/`.
- **Results at 10,000 opponents:** 9/9 checks pass under both score models.
  - Crude MC chose a poor mean–variance λ: 0.08 (lognormal) and 0.10 (normal).
  - IS chose the best candidate: 0.05 and 0.06.
  - The best candidate's gain over max projection about doubles: $0.75 and $1.89, against $0.38 and $0.87 with the power law.
- **Report:** Section 5.4 and Table 5 added, plus one summary bullet, a sentence in the conclusions and the reference. Still 9 pages, after these layout changes:
  - margins 0.85 in
  - `\footnotesize` tables
  - smaller captions
  - tighter float spacing
- **Results at 100,000 opponents** (`results_lognormal_mme_100k/`, `results_normal_mme_100k/`; about 2.5 h per score model, the two run in parallel): 9/9 checks pass under both score models.
  - First place gets $20,052 per $1 (23.6% of the pool), and 24,699 places are paid.
  - IS variance reduction (median) rises to 7.9 (lognormal) and 9.1 (normal).
  - Best candidates beat max projection (reference payouts): mean–variance by $3.84 and $2.91; mean–upside-CVaR (λ 0.7–1) by $2.55 and $2.99. This is the first case where our objective's candidates beat max projection.
  - Single selections on the test contests:
    - lognormal: crude MC chose max projection ($2.62); paper + IS chose λ = 0.03 (+$2.70) and ours + IS chose λ = 1 (+$2.88), Holm p = 0.083 for both.
    - normal: crude MC chose λ = 0.06 (+$5.33, Holm p = 0.19); paper + IS chose max projection ($8.51); ours + IS chose λ = 1 (+$3.19, p = 0.25).
  - Repeated selection: IS beat crude MC in all 12 method × budget × score cases, by $0.28 to $1.12; 5 are significant at the 5% level.
  - Payouts are very noisy: max projection earned $2.62 on the test run against $5.33 on the check run.
  - Report: two columns and a mean–upside-CVaR row added to Table 5, one paragraph in Section 5.4, and one sentence each in the summary and conclusions. To stay at 9 pages, several sentences were tightened and the Figure 1 width went from 0.66 to 0.56.
- The mme run logs are saved as `run_log.txt`, like the other folders.

### Report readability pass (Dec 9)
- The report is now 10 pages; the team said 10 is acceptable.
- Section 5.4 has a guided discussion of Table 5 with bold headings: how to read it, what a good candidate is worth, why choosing it is harder, and why importance sampling matters more as the contest grows.
- Naming: the method is "mean–variance" everywhere. "Haugh and Singal's method" is used where the text means their paper. "The paper's …" is gone, because it could be read as this report.
- Terms are now defined at first use:
  - field
  - maximum projection
  - projection
  - crude Monte Carlo
  - ownership shares
  - "chalky"
  - λ*
  - the power-law formula A r^(−g)
  - the table abbreviations Proj., ROI and Top 1%
- Added:
  - a section roadmap at the end of the introduction
  - the intuition for why variance helps (Section 3.1) and for the importance-sampling shift (Section 4)
  - a note that δ is the score vector X

## Still to do

### Step 4: experiments (done; kept for reference)
- ✅ **A. Main comparison** (run on 40,000 test contests rather than the planned 2,000, which would have had SEs near $0.75), for both lognormal and normal player scores:

  | Strategy | Candidates | Selection |
  |---|---|---|
  | Paper | mean–variance | crude MC |
  | + upside-CVaR | mean–upside-CVaR | crude MC |
  | + IS | mean–variance | IS |
  | Ours | mean–upside-CVaR | IS |
  | Benchmark | max projection | — |
  | Benchmark | typical field lineup | — |

  Report ROI, cash, top-1% and top-0.1% rates; paired tests against the paper and against max projection, clustered by field, with a Holm correction.
- ✅ **B. Does IS pick better lineups?** Repeat selection about 50 times at equal budgets (500 / 1,000 / 2,000 draws). Measure how often each estimator picks the truly best candidate, and its average shortfall.
- ✅ **C. Skewness:** does upside-CVaR's advantage (if any) appear only with lognormal scores?
- ⬜ Optional sensitivity check: α = 0.99 for mean–upside-CVaR.

### Step 5: report
- ✅ Section 4: importance sampling for selection
- ✅ Section 5: results (Table 3 out-of-sample test, Table 4 repeated selection, Figure 1 from `make_report_figures.py`, 5.3 normal vs. lognormal)
- ✅ Section 6: conclusions and limitations
- ✅ Summary results filled in; validation now −14.5% (CI −15.3% to −13.8%); Section 2.4 says 40,000 test contests; normal marginals described in 2.2
- ✅ Length: **under 10 pages** (decided Dec 7; was 8). Now 9 pages, using 0.9-inch margins, compact headings and a smaller bibliography font
- ⬜ Final read-through by the team
- ⬜ Email the PDF before **Dec 9, 5:00 PM**

## Schedule

| Day | Work |
|---|---|
| Sun, Dec 6 | ✅ Steps 1–3, report draft (summary, sections 1–3) |
| Mon, Dec 7 | ✅ Normal option; ✅ Step 4 runs (Section 4 of the report ✅ done early) |
| Tue, Dec 8 | ✅ Sections 5–6 drafted early (Dec 7); team read-through and edits |
| Wed, Dec 9 | Final edits; submit before 5 PM |
