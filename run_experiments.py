"""Final-report plan, step 4: experiments on the lineups built and chosen by run_methods.py.

    python run_experiments.py                   # lognormal scores: results_lognormal/
    python run_experiments.py --scores normal   # normal scores:    results_normal/
    python run_experiments.py --quick           # smoke test (writes nothing over full results)
    python run_experiments.py --opponents 100000  # larger field: results_lognormal_100k/
    python run_experiments.py --payout mme2017  # real 2017 payouts: results_lognormal_mme/

Run run_methods.py (with the same --scores) first. Experiment C (does skewness matter?) is
the comparison of the two score models' results.

A. Out-of-sample test (stream cfg.seed_test): n_test_fields x n_test_draws new
   contests. Every distinct candidate, and so every strategy in selection.csv, plays the same
   contests (common random numbers), together with n_field_lineup_baseline held-out lineups
   per field drawn like the field (a typical entry). Comparisons are paired, computed on
   per-field means (clustered by field), with a Holm correction over the tests in the table.
B. Does importance sampling pick better lineups? n_rep_selections independent repeats of the
   selection step (own streams), each with max(rep_budget_fields) fields x n_select_draws draws
   for crude MC and the same number of IS draws on the same fields; smaller budgets use the
   first fields of each repeat. Each pick is scored by its reference payout: the average of
   the check run (run_methods.py, 40,000 contests) and the test run of A, neither of which is
   used for selection.

Outputs (in the results folder): test_strategies.csv, test_paired.csv, test_candidates.csv,
repeated_picks.csv, repeated_summary.csv, experiments_info.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent / "src"))
from dfs.config import Config  # noqa: E402
from dfs.contest import Contest  # noqa: E402
from dfs.field import FieldModel  # noqa: E402
from dfs.importance import MixtureIS, field_relative_direction  # noqa: E402
from dfs.optimize import lineup_scores  # noqa: E402
from dfs.outcomes import OutcomeModel  # noqa: E402
from dfs.slate import build_correlation, build_slate  # noqa: E402
from run_methods import default_folder  # noqa: E402

PAPER, OURS = "Paper (mean-variance)", "Ours (mean-upside-CVaR)"
TYPICAL = "Typical field lineup"


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def mean_ci(x, level=0.95):
    """Mean, SE and t-interval of per-field values x."""
    x = np.asarray(x, float)
    n = len(x)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return m, se, m - h, m + h


def holm(p):
    """Holm-adjusted p-values (NaN entries are left out)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    m, running = len(order), 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out


def lambda_label(lams):
    lams = sorted(lams)
    return f"{lams[0]:g}" if len(lams) == 1 else f"{lams[0]:g}-{lams[-1]:g}"


def main(scores: str, folder: str, quick: bool, opponents: int = None, payout: str = "powerlaw"):
    RES = Path(__file__).parent / folder
    OUT = RES / "quick" if quick else RES
    OUT.mkdir(exist_ok=True)
    cfg = Config(payout=payout)
    if opponents:
        cfg.n_opponents = opponents
    if quick:
        cfg.n_test_fields, cfg.n_test_draws = 10, 20
        cfg.n_rep_selections, cfg.rep_budget_fields, cfg.n_select_draws = 3, (2, 4), 20
        cfg.n_field_lineup_baseline = 50

    slate = build_slate(cfg.n_teams, cfg.seed_slate)
    om = OutcomeModel(slate, build_correlation(slate), scores)
    fm = FieldModel(slate, cfg)
    O = cfg.n_opponents
    contest = Contest(cfg, O + 1)
    n_paid, n_top1, n_top01 = int((contest.pay > 0).sum()), int(round(0.01 * (O + 1))), \
        max(1, int(round(0.001 * (O + 1))))
    info = json.load(open(RES / "run_info.json"))
    assert info.get("scores", "lognormal") == scores, "run run_methods.py with the same --scores first"
    assert info["n_opponents"] == O, "run run_methods.py with the same --opponents first"
    assert info.get("payout", "powerlaw") == cfg.payout, "run run_methods.py with the same --payout first"

    cand = pd.read_csv(RES / "candidates.csv")
    chosen = pd.read_csv(RES / "selection.csv")
    keys = list(dict.fromkeys(cand["lineup"]))                  # distinct candidates, first-seen order
    lineups = np.array([np.array(k.split(), int) for k in keys])
    K = len(keys)
    kidx = {k: i for i, k in enumerate(keys)}
    members = {m: [kidx[k] for k in dict.fromkeys(g["lineup"])] for m, g in cand.groupby("method", sort=False)}
    labels = {(m, k): lambda_label(g.loc[g["lineup"] == k, "lambda"])
              for m, g in cand.groupby("method", sort=False) for k in g["lineup"].unique()}
    truth = cand.drop_duplicates("lineup").set_index("lineup").loc[keys]
    log(f"{scores} scores: {K} distinct candidates, strategies: {', '.join(chosen['strategy'])}")

    def play(field, pts):
        F, S = lineup_scores(pts, field), lineup_scores(pts, lineups)
        pay, rank = np.zeros((K, len(pts))), np.zeros((K, len(pts)), dtype=int)
        for d in range(len(pts)):
            pay[:, d], rank[:, d] = contest.evaluate(np.sort(F[:, d]), S[:, d])
        return pay, rank

    # ============================ A: out-of-sample test ============================
    rng = np.random.default_rng(cfg.seed_test)
    nf, nd, nb = cfg.n_test_fields, cfg.n_test_draws, cfg.n_field_lineup_baseline
    pf = {k: np.zeros((K, nf)) for k in ("pay", "cash", "top1", "top01")}
    bf = {k: np.zeros(nf) for k in ("pay", "cash", "top1", "top01")}
    for f in range(nf):
        allf, _ = fm.generate(rng, n_opponents=O + nb)
        held, field = allf[:nb], allf[nb:]
        pts, _ = om.sample(nd, rng)
        F, S, B = lineup_scores(pts, field), lineup_scores(pts, lineups), lineup_scores(pts, held)
        pay, rank = np.zeros((K, nd)), np.zeros((K, nd), dtype=int)
        bpay, brank = np.zeros((nb, nd)), np.zeros((nb, nd), dtype=int)
        for d in range(nd):
            fs = np.sort(F[:, d])
            pay[:, d], rank[:, d] = contest.evaluate(fs, S[:, d])
            bpay[:, d], brank[:, d] = contest.evaluate(fs, B[:, d])
        for k, (p, r) in {"pay": (pay, None), "cash": (None, n_paid), "top1": (None, n_top1),
                          "top01": (None, n_top01)}.items():
            pf[k][:, f] = pay.mean(axis=1) if p is not None else (rank <= r).mean(axis=1)
            bf[k][f] = bpay.mean() if p is not None else (brank <= r).mean()
        if (f + 1) % 50 == 0:
            log(f"test field {f + 1}/{nf}")
    log(f"test: {nf * nd} contests ({nf} fields x {nd} draws), {nb} typical field lineups per field")

    tc = pd.DataFrame({"lineup": keys})
    for k in pf:
        m = pf[k].mean(axis=1)
        tc[f"test_{k}"] = m
    tc["test_se"] = pf["pay"].std(axis=1, ddof=1) / np.sqrt(nf)
    tc["test_roi"] = tc["test_pay"] / cfg.entry_fee - 1
    tc["check_payout"], tc["check_se"] = truth["truth_payout"].to_numpy(), truth["truth_se"].to_numpy()
    tc["ref_payout"] = (tc["test_pay"] + tc["check_payout"]) / 2          # 80,000 contests
    tc["ref_se"] = np.sqrt(tc["test_se"] ** 2 + tc["check_se"] ** 2) / 2
    tc["proj"] = truth["proj"].to_numpy()
    tc["methods"] = [" / ".join(f"{m.split(' (')[0]} lambda {labels[(m, k)]}" for m in members
                                if (m, k) in labels) for k in keys]
    tc.to_csv(OUT / "test_candidates.csv", index=False)

    strat_rows, per_field = [], {}
    for _, c in chosen.iterrows():
        i = kidx[c["lineup"]]
        per_field[c["strategy"]] = pf["pay"][i]
        row = {"strategy": c["strategy"], "lambda_star": c["lambda_star"], "lineup": c["lineup"]}
        m, se, lo, hi = mean_ci(pf["pay"][i])
        row.update(payout=m, payout_se=se, roi=m - 1, roi_lo=lo - 1, roi_hi=hi - 1)
        for k in ("cash", "top1", "top01"):
            row[f"p_{k}"] = pf[k][i].mean()
        row["proj"] = truth["proj"].iloc[i]
        strat_rows.append(row)
    m, se, lo, hi = mean_ci(bf["pay"])
    t_typ = stats.ttest_1samp(bf["pay"], cfg.entry_fee * (1 - cfg.rake))
    strat_rows.append({"strategy": TYPICAL, "payout": m, "payout_se": se, "roi": m - 1,
                       "roi_lo": lo - 1, "roi_hi": hi - 1, "p_cash": bf["cash"].mean(),
                       "p_top1": bf["top1"].mean(), "p_top01": bf["top01"].mean(),
                       "p_vs_theory": t_typ.pvalue})
    per_field[TYPICAL] = bf["pay"]
    strat = pd.DataFrame(strat_rows)
    strat.to_csv(OUT / "test_strategies.csv", index=False)

    lineup_of = dict(zip(chosen["strategy"], chosen["lineup"]))
    # every strategy vs the paper's method and vs max projection; both of those vs a typical
    # entry. A pair of identical lineups has no test; a repeated pair of lineups is tested once.
    others = [s for s in chosen["strategy"]]
    pairs = [(s, PAPER) for s in others if s != PAPER] + \
            [(s, "Max projection") for s in others if s != "Max projection"] + \
            [(PAPER, TYPICAL), ("Max projection", TYPICAL)]
    paired = []
    for s, ref in pairs:
        ls, lr = lineup_of.get(s, TYPICAL), lineup_of.get(ref, TYPICAL)
        row = {"strategy": s, "vs": ref, "same_lineup": ls == lr, "pair": frozenset((ls, lr))}
        if ls != lr:
            d = per_field[s] - per_field[ref]
            m, se, lo, hi = mean_ci(d)
            row.update(diff=m, diff_se=se, diff_lo=lo, diff_hi=hi,
                       p_value=stats.ttest_1samp(d, 0.0).pvalue)
        paired.append(row)
    paired = pd.DataFrame(paired)
    if "p_value" not in paired:
        paired["p_value"] = np.nan
    first = ~paired["pair"].duplicated()                     # each pair of lineups counts once
    p_first = paired["p_value"].where(first)
    adj = pd.Series(holm(p_first.to_numpy()), index=paired.index)
    paired["p_holm"] = paired["pair"].map(dict(zip(paired.loc[first, "pair"], adj[first])))
    paired["p_holm"] = paired["p_holm"].where(~paired["same_lineup"])
    paired = paired.drop(columns="pair")
    paired.to_csv(OUT / "test_paired.csv", index=False)

    # ============================ B: repeated selection ============================
    ref = tc["ref_payout"].to_numpy()
    best = {m: idx[int(np.argmax(ref[idx]))] for m, idx in members.items()}
    budgets, nfb, ndb = cfg.rep_budget_fields, max(cfg.rep_budget_fields), cfg.n_select_draws
    picks = []
    for r in range(cfg.n_rep_selections):
        rng_c = np.random.default_rng([cfg.seed_select, 4, r])        # own streams per repeat
        rng_i = np.random.default_rng([cfg.seed_is, 4, r])
        pc, pi = np.zeros((K, nfb)), np.zeros((K, nfb))
        for f in range(nfb):
            field, _ = fm.generate(rng_c)
            pts, _ = om.sample(ndb, rng_c)
            pc[:, f] = play(field, pts)[0].mean(axis=1)
            thetas = np.array([cfg.is_tilt * field_relative_direction(om, l, field) for l in lineups])
            pts_i, w, _ = MixtureIS(om, thetas, cfg.is_pi0).sample(ndb, rng_i)
            pi[:, f] = (play(field, pts_i)[0] * w).mean(axis=1)
        for b in budgets:
            for est, pfx in (("crude MC", pc), ("IS", pi)):
                e = pfx[:, :b].mean(axis=1)
                for m, idx in members.items():
                    j = idx[int(np.argmax(e[idx]))]
                    picks.append({"rep": r, "budget_contests": b * ndb, "method": m, "estimator": est,
                                  "lineup": keys[j], "lambda": labels[(m, keys[j])],
                                  "estimate": e[j], "ref_payout": ref[j],
                                  "picked_best": j == best[m], "regret": ref[best[m]] - ref[j]})
        log(f"repeat {r + 1}/{cfg.n_rep_selections}")
    picks = pd.DataFrame(picks)
    picks.to_csv(OUT / "repeated_picks.csv", index=False)

    summ = []
    R = cfg.n_rep_selections
    for (m, b), g in picks.groupby(["method", "budget_contests"], sort=False):
        gc = g[g["estimator"] == "crude MC"].set_index("rep")
        gi = g[g["estimator"] == "IS"].set_index("rep")
        for est, gg in (("crude MC", gc), ("IS", gi)):
            summ.append({"method": m, "budget_contests": b, "estimator": est,
                         "p_best": gg["picked_best"].mean(),
                         "p_best_se": np.sqrt(gg["picked_best"].mean() * (1 - gg["picked_best"].mean()) / R),
                         "mean_ref_payout": gg["ref_payout"].mean(),
                         "mean_ref_payout_se": gg["ref_payout"].std(ddof=1) / np.sqrt(R),
                         "mean_regret": gg["regret"].mean(),
                         "picks": "; ".join(f"{lam}: {n}" for lam, n in gg["lambda"].value_counts().items())})
        d = gi["ref_payout"] - gc["ref_payout"]
        summ[-1]["is_minus_crude"] = d.mean()
        summ[-1]["is_minus_crude_se"] = d.std(ddof=1) / np.sqrt(R)
        summ[-1]["is_minus_crude_p"] = stats.ttest_1samp(d, 0.0).pvalue if d.std() > 0 else np.nan
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "repeated_summary.csv", index=False)

    json.dump({"scores": scores, "quick": quick, "n_opponents": O, "payout": cfg.payout, "test_contests": nf * nd, "test_fields": nf,
               "typical_lineups_per_field": nb, "n_rep_selections": R,
               "rep_budgets_contests": [b * ndb for b in budgets],
               "best_by_ref": {m: keys[j] for m, j in best.items()}},
              open(OUT / "experiments_info.json", "w"), indent=2)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 70):
        print(tc.drop(columns=["lineup"]).round(3).to_string())
        print(strat.drop(columns=["lineup"]).round(4).to_string(index=False))
        print(paired.round(4).to_string(index=False))
        print(summ.round(3).to_string(index=False))
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", choices=("lognormal", "normal"), default="lognormal")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--opponents", type=int, default=None, help="field size O (default 10,000)")
    ap.add_argument("--payout", choices=("powerlaw", "mme2017"), default="powerlaw")
    a = ap.parse_args()
    main(a.scores, a.out or default_folder(a.scores, a.opponents, a.payout), a.quick, a.opponents, a.payout)
