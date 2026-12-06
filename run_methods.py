"""Final-report plan, steps 1-2: candidate lineups for the paper's method and for our
mean-CVaR extension, with each method's best lambda chosen by simulated expected payout.

    python run_methods.py            # full run (about 2-3 minutes)
    python run_methods.py --quick    # smoke test

Field: the paper's Algorithm 1 only (no sharks), 10,000 opponents.
Separate random streams, so nothing is chosen on the data used to build it:
  generation (cfg.seed_gen):    n_gen_fields x n_gen_draws scenarios. Used for
                                Cov(points, G) in the paper's method and as the
                                scenarios of our mean-CVaR objective.
  selection  (cfg.seed_select): n_select_fields x n_select_draws contests. Expected
                                payout of every candidate, by crude Monte Carlo
                                (step 3 will add importance sampling here).
  test       (cfg.seed_test):   not used yet (step 4, out-of-sample evaluation).
G is the score needed for the top 0.1% of the field (10th best of 10,000 opponents).

Outputs in results_methods/: candidates.csv, selection.csv, checks.csv, run_info.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from dfs.config import Config  # noqa: E402
from dfs.contest import Contest  # noqa: E402
from dfs.field import FieldModel, lineup_has_stack  # noqa: E402
from dfs.methods import (cov_with, lognormal_moments, mean_cvar_ascent,  # noqa: E402
                         mean_cvar_exact, mean_cvar_values, mv_lineup)
from dfs.optimize import LineupMILP, lineup_scores, unique_lineups  # noqa: E402
from dfs.outcomes import OutcomeModel  # noqa: E402
from dfs.slate import build_correlation, build_slate  # noqa: E402


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def mv_values(lineups, mu, Sigma, sigma_dG, lam):
    """Paper's objective for many lineups [K, 9] at once."""
    X = np.zeros((len(lineups), len(mu)))
    np.put_along_axis(X, lineups, 1.0, axis=1)
    return X @ mu + lam * (np.einsum("kp,pq,kq->k", X, Sigma, X) - 2 * X @ sigma_dG)


def key(lineup):
    return " ".join(map(str, lineup))


def main(quick: bool, out: str, exact_check: bool):
    OUT = Path(__file__).parent / out
    OUT.mkdir(exist_ok=True)
    cfg = Config()
    cfg.shark_frac = 0.0                       # the paper's field
    if quick:
        cfg.n_gen_fields, cfg.n_gen_draws = 5, 40
        cfg.n_select_fields, cfg.n_select_draws = 10, 50
        cfg.cvar_random_starts = 10

    slate = build_slate(cfg.n_teams, cfg.seed_slate)
    R = build_correlation(slate)
    om = OutcomeModel(slate, R)
    fm = FieldModel(slate, cfg)
    lm = LineupMILP(slate, cfg)
    O = cfg.n_opponents
    top_k = max(1, int(round(0.001 * (O + 1))))
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        log(f"check {'PASS' if ok else 'FAIL'}: {name}  {detail}")

    # ---------------- generation scenarios ----------------
    rng_gen = np.random.default_rng(cfg.seed_gen)
    D, G, ref_field = [], [], None
    for f in range(cfg.n_gen_fields):
        field, _ = fm.generate(rng_gen)
        pts, _ = om.sample(cfg.n_gen_draws, rng_gen)
        F = lineup_scores(pts, field)
        G.append(-np.sort(-F, axis=0)[top_k - 1])
        D.append(pts)
        if f == 0:
            ref_field = np.unique(field, axis=0)          # reference lineups for the checks
    D, G = np.concatenate(D), np.concatenate(G)
    log(f"generation: {len(G)} scenarios, G mean {G.mean():.1f} sd {G.std():.1f}")

    mu, Sigma = lognormal_moments(om)
    sigma_dG = cov_with(D, G)
    check("player means equal projections", np.allclose(mu, slate["proj"].to_numpy()),
          f"max diff {np.abs(mu - slate['proj'].to_numpy()).max():.2e}")
    # covariance check on lineup scores (sample vs exact) for 200 field lineups
    Xr = np.zeros((200, len(mu)))
    np.put_along_axis(Xr, ref_field[:200], 1.0, axis=1)
    sd_exact = np.sqrt(np.einsum("kp,pq,kq->k", Xr, Sigma, Xr))
    sd_sample = lineup_scores(D, ref_field[:200]).std(axis=1, ddof=1)
    rel = np.abs(sd_sample / sd_exact - 1)
    check("lineup SD: exact covariance vs generation sample", np.median(rel) < 0.05,
          f"median rel. diff {np.median(rel):.3f}, max {rel.max():.3f}")

    # ---------------- step 1: the paper's mean-variance candidates ----------------
    b1 = lm.solve(mu)
    rows = []
    for lam in cfg.mv_lambda_grid:
        lineup, obj = mv_lineup(lm, mu, Sigma, sigma_dG, lam)
        rows.append({"method": "Paper (mean-variance)", "lambda": lam, "lineup": key(lineup),
                     "objective": obj})
        best_ref = mv_values(ref_field, mu, Sigma, sigma_dG, lam).max()
        if obj < best_ref - 1e-6:
            check(f"mean-variance optimum beats all field lineups (lambda={lam})", False,
                  f"{obj:.3f} < {best_ref:.3f}")
    check("mean-variance lambda=0 is max projection", rows[0]["lineup"] == key(b1))
    check("mean-variance optimum >= every field lineup's objective, all lambdas",
          all(c["passed"] for c in checks if c["check"].startswith("mean-variance optimum beats")),
          f"{len(ref_field)} field lineups")
    mv_lineups = unique_lineups([np.array(r["lineup"].split(), int) for r in rows])
    log(f"paper: {len(cfg.mv_lambda_grid)} lambdas -> {len(mv_lineups)} distinct lineups")

    # ---------------- step 2: our mean-CVaR candidates ----------------
    rng_ascent = np.random.default_rng(cfg.seed_gen + 11)
    a = cfg.cvar_alpha
    prev = []
    cvar_fail = []
    for lam in cfg.cvar_lambda_grid:
        starts = [b1, *mv_lineups, *prev]
        lineup, val, iters = mean_cvar_ascent(lm, mu, D, G, lam, a, starts,
                                              n_random=cfg.cvar_random_starts, rng=rng_ascent)
        prev.append(lineup)
        rows.append({"method": "Ours (mean-CVaR)", "lambda": lam, "lineup": key(lineup),
                     "objective": val, "ascent_max_iter": max(iters)})
        pool_vals = mean_cvar_values(np.vstack([ref_field, mv_lineups]), mu, D, G, lam, a)
        if val < pool_vals.max() - 1e-6:
            cvar_fail.append(lam)
    check("mean-CVaR lambda=0 is max projection",
          [r for r in rows if r["method"].startswith("Ours")][0]["lineup"] == key(b1))
    check("mean-CVaR optimum >= every field lineup and paper candidate, all lambdas",
          not cvar_fail, f"failed at lambda {cvar_fail}" if cvar_fail else
          f"{len(ref_field) + len(mv_lineups)} reference lineups")
    cand = pd.DataFrame(rows)
    log(f"ours: {len(cfg.cvar_lambda_grid)} lambdas -> {cand.loc[cand.method.str.startswith('Ours'), 'lineup'].nunique()} distinct lineups")

    exact_rows = []
    if exact_check:
        S_sub = len(G)                 # the same scenarios the ascent method uses
        for lam in (0.3, 0.6, 1.0):
            le, ve, msg, gap = mean_cvar_exact(lm, mu, D[:S_sub], G[:S_sub], lam, a, time_limit=240)
            la, va, _ = mean_cvar_ascent(lm, mu, D[:S_sub], G[:S_sub], lam, a,
                                         [b1, *mv_lineups], n_random=cfg.cvar_random_starts,
                                         rng=np.random.default_rng(5))
            exact_rows.append({"lambda": lam, "scenarios": S_sub, "ascent": va, "exact_best": ve,
                               "exact_status": msg, "exact_gap": gap})
            log(f"exact check lambda={lam}: ascent {va:.3f} vs exact best {ve:.3f} ({msg})")
        pd.DataFrame(exact_rows).to_csv(OUT / "exact_check.csv", index=False)

    # ---------------- selection: expected payout by crude Monte Carlo ----------------
    lineups = unique_lineups([np.array(k.split(), int) for k in cand["lineup"]] + [b1])
    keys = [key(l) for l in lineups]
    rng_sel = np.random.default_rng(cfg.seed_select)
    contest = Contest(cfg, O + 1)
    n_paid, n_top1 = int(cfg.paid_frac * (O + 1)), int(round(0.01 * (O + 1)))
    nf, nd = cfg.n_select_fields, cfg.n_select_draws
    pay = np.zeros((len(lineups), nf, nd))
    rank = np.zeros((len(lineups), nf, nd), dtype=int)
    for f in range(nf):
        field, _ = fm.generate(rng_sel)
        pts, _ = om.sample(nd, rng_sel)
        F = lineup_scores(pts, field)
        S = lineup_scores(pts, lineups)
        for d in range(nd):
            pay[:, f, d], rank[:, f, d] = contest.evaluate(np.sort(F[:, d]), S[:, d])
    log(f"selection: {nf * nd} contests ({nf} fields x {nd} draws), {len(lineups)} distinct lineups")

    per_field = pay.mean(axis=2)                              # [K, nf]
    sel = pd.DataFrame({
        "lineup": keys,
        "exp_payout": per_field.mean(axis=1),
        "se": per_field.std(axis=1, ddof=1) / np.sqrt(nf),    # clustered by field
        "p_cash": (rank <= n_paid).mean(axis=(1, 2)),
        "p_top1": (rank <= n_top1).mean(axis=(1, 2)),
        "p_top01": (rank <= top_k).mean(axis=(1, 2)),
    })
    sel["roi"] = sel["exp_payout"] / cfg.entry_fee - 1
    X = np.zeros((len(lineups), len(mu)))
    np.put_along_axis(X, lineups, 1.0, axis=1)
    sel["proj"] = X @ mu
    sel["sd"] = np.sqrt(np.einsum("kp,pq,kq->k", X, Sigma, X))
    sel["cov_G"] = X @ sigma_dG
    sel["ucvar_vs_G"] = mean_cvar_values(lineups, mu, D, G, 1.0, a)
    sel["has_stack"] = lineup_has_stack(lineups, slate)
    sel["players"] = ["; ".join(slate.loc[l, "name"]) for l in lineups]
    cand = cand.merge(sel, on="lineup", how="left")

    # each method's lambda* = the candidate with the highest simulated expected payout
    chosen = []
    for m, g in cand.groupby("method", sort=False):
        best = g.loc[g["exp_payout"].idxmax()]
        chosen.append({"strategy": m, "lambda_star": best["lambda"], "lineup": best["lineup"]})
    chosen.append({"strategy": "Max projection", "lambda_star": np.nan, "lineup": key(b1)})
    chosen = pd.DataFrame(chosen).merge(sel, on="lineup", how="left")
    cand["chosen"] = [any((c["strategy"] == m) and (c["lineup"] == l) for _, c in chosen.iterrows())
                      for m, l in zip(cand["method"], cand["lineup"])]

    # paired differences in expected payout on the selection contests (clustered by field)
    idx = {k: i for i, k in enumerate(keys)}
    for i, c in chosen.iterrows():
        for ref_name in ("Paper (mean-variance)", "Max projection"):
            r = chosen.loc[chosen["strategy"] == ref_name, "lineup"].iloc[0]
            dpf = per_field[idx[c["lineup"]]] - per_field[idx[r]]
            col = "vs_paper" if ref_name.startswith("Paper") else "vs_maxproj"
            chosen.loc[i, f"diff_{col}"] = dpf.mean()
            chosen.loc[i, f"diff_{col}_se"] = dpf.std(ddof=1) / np.sqrt(nf) if dpf.any() else 0.0

    cand.to_csv(OUT / "candidates.csv", index=False)
    chosen.to_csv(OUT / "selection.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
    json.dump({"quick": quick, "n_opponents": O, "shark_frac": cfg.shark_frac,
               "generation_scenarios": int(len(G)), "selection_contests": int(nf * nd),
               "mv_lambda_grid": list(cfg.mv_lambda_grid),
               "cvar_lambda_grid": list(cfg.cvar_lambda_grid), "cvar_alpha": a,
               "cvar_random_starts": cfg.cvar_random_starts, "G_mean": float(G.mean()),
               "checks_passed": int(sum(c["passed"] for c in checks)), "checks_total": len(checks)},
              open(OUT / "run_info.json", "w"), indent=2)

    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 60):
        print(cand[["method", "lambda", "objective", "proj", "sd", "cov_G", "roi", "se",
                    "p_top01", "chosen"]].round(3).to_string(index=False))
        print(chosen[["strategy", "lambda_star", "roi", "se", "p_cash", "p_top1", "p_top01", "proj",
                      "sd", "has_stack", "diff_vs_paper", "diff_vs_paper_se", "diff_vs_maxproj",
                      "diff_vs_maxproj_se"]].round(4).to_string(index=False))
        for _, c in chosen.iterrows():
            print(f"{c['strategy']:24s} {c['players']}")
    log(f"done: {sum(c['passed'] for c in checks)}/{len(checks)} checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results_methods")
    ap.add_argument("--exact-check", action="store_true",
                    help="also run the slow exact mean-CVaR MILP (4 min per lambda, 3 lambdas)")
    a = ap.parse_args()
    main(a.quick, a.out, a.exact_check)
