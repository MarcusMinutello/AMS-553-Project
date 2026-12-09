"""Final-report plan, steps 1-3: candidate lineups for the paper's method and for our
mean-upside-CVaR extension, with each method's best lambda chosen by simulated expected
payout, estimated both by crude Monte Carlo (the paper) and by importance sampling (ours).

    python run_methods.py                   # full run, lognormal scores (about 4 minutes)
    python run_methods.py --scores normal   # same with normal scores -> results_normal/
    python run_methods.py --quick           # smoke test
    python run_methods.py --opponents 100000  # larger field -> results_lognormal_100k/
    python run_methods.py --payout mme2017  # real 2017 Millionaire Maker payouts -> results_lognormal_mme/
    python run_methods.py --is-pilot        # rerun the pilot that chose the IS settings
Step 4 (out-of-sample test, repeated selection) is run_experiments.py, which reads these outputs.

Field: the paper's Algorithm 1, 10,000 opponents.
Separate random streams, so nothing is chosen on the data used to build it:
  generation (cfg.seed_gen):    n_gen_fields x n_gen_draws scenarios. Used for
                                Cov(points, G) in the paper's method and as the
                                scenarios of our mean-upside-CVaR objective.
  selection  (cfg.seed_select): n_select_fields x n_select_draws contests: expected
                                payout of every candidate by crude Monte Carlo.
  IS         (cfg.seed_is):     the same selection fields with n_select_draws
                                importance-sampled score draws each (defensive mixture
                                tilted toward each candidate beating the field).
  truth      (cfg.seed_is + 1): a large crude run, used only to check the estimates
                                and to name the truly best candidate.
  pilot      (cfg.seed_is + 2): --is-pilot only.
  test       (cfg.seed_test):   run_experiments.py only (step 4).
G is the score needed for the top 0.1% of the field (10th best of 10,000 opponents).

Outputs in results_lognormal/: candidates.csv, selection.csv, checks.csv, run_info.json
(and is_pilot.csv, exact_check.csv from the optional flags).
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
from dfs.importance import MixtureIS, field_relative_direction  # noqa: E402
from dfs.methods import (cov_with, mean_cvar_ascent,  # noqa: E402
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


def main(quick: bool, out: str, exact_check: bool, scores: str = "lognormal", opponents: int = None,
         payout: str = "powerlaw"):
    OUT = Path(__file__).parent / out / ("quick" if quick else "")   # a smoke test never overwrites results
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Config(payout=payout)
    if opponents:
        cfg.n_opponents = opponents
    if quick:
        cfg.n_gen_fields, cfg.n_gen_draws = 5, 40
        cfg.n_select_fields, cfg.n_select_draws = 10, 50
        cfg.cvar_random_starts = 10

    slate = build_slate(cfg.n_teams, cfg.seed_slate)
    R = build_correlation(slate)
    om = OutcomeModel(slate, R, scores)
    log(f"player scores: {scores}; field of {cfg.n_opponents:,} opponents; payout {cfg.payout}")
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
    accept, stacked, field_proj = [], [], []
    proj = slate["proj"].to_numpy(float)
    for f in range(cfg.n_gen_fields):
        field, _ = fm.generate(rng_gen)
        accept.append(fm.acceptance_rate); stacked.append(fm.stack_rate)
        field_proj.append(proj[field].sum(axis=1).mean())
        pts, _ = om.sample(cfg.n_gen_draws, rng_gen)
        F = lineup_scores(pts, field)
        G.append(-np.sort(-F, axis=0)[top_k - 1])
        D.append(pts)
        if f == 0:
            ref_field = np.unique(field, axis=0)          # reference lineups for the checks
    D, G = np.concatenate(D), np.concatenate(G)
    field_stats = {"field_acceptance_rate": float(np.mean(accept)), "field_stack_rate": float(np.mean(stacked)),
                   "field_mean_projection": float(np.mean(field_proj)),
                   "corr_min_eigenvalue": float(np.linalg.eigvalsh(R).min()),
                   "corr_nonzero_pairs": int((np.abs(np.triu(R, 1)) > 0).sum())}
    log(f"field: acceptance {field_stats['field_acceptance_rate']:.3f}, mean projection "
        f"{field_stats['field_mean_projection']:.1f}; R min eigenvalue {field_stats['corr_min_eigenvalue']:.3f}, "
        f"{field_stats['corr_nonzero_pairs']} nonzero pairs")
    log(f"generation: {len(G)} scenarios, G mean {G.mean():.1f} sd {G.std():.1f}")

    mu, Sigma = om.moments()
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

    # ---------------- step 2: our mean-upside-CVaR candidates ----------------
    rng_ascent = np.random.default_rng(cfg.seed_gen + 11)
    a = cfg.cvar_alpha
    prev = []
    cvar_fail = []
    for lam in cfg.cvar_lambda_grid:
        starts = [b1, *mv_lineups, *prev]
        lineup, val, iters = mean_cvar_ascent(lm, mu, D, G, lam, a, starts,
                                              n_random=cfg.cvar_random_starts, rng=rng_ascent)
        prev.append(lineup)
        rows.append({"method": "Ours (mean-upside-CVaR)", "lambda": lam, "lineup": key(lineup),
                     "objective": val, "ascent_max_iter": max(iters)})
        pool_vals = mean_cvar_values(np.vstack([ref_field, mv_lineups]), mu, D, G, lam, a)
        if val < pool_vals.max() - 1e-6:
            cvar_fail.append(lam)
    check("mean-upside-CVaR lambda=0 is max projection",
          [r for r in rows if r["method"].startswith("Ours")][0]["lineup"] == key(b1))
    check("mean-upside-CVaR optimum >= every field lineup and paper candidate, all lambdas",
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

    # ---------------- selection: expected payout, crude Monte Carlo vs importance sampling ----
    lineups = unique_lineups([np.array(k.split(), int) for k in cand["lineup"]] + [b1])
    keys = [key(l) for l in lineups]
    K = len(lineups)
    contest = Contest(cfg, O + 1)
    n_paid, n_top1 = int((contest.pay > 0).sum()), int(round(0.01 * (O + 1)))

    def play(field, pts):
        """Payout and rank of every candidate in each of the contests (field, pts[d])."""
        F = lineup_scores(pts, field)
        S = lineup_scores(pts, lineups)
        pay, rank = np.zeros((K, len(pts))), np.zeros((K, len(pts)), dtype=int)
        for d in range(len(pts)):
            pay[:, d], rank[:, d] = contest.evaluate(np.sort(F[:, d]), S[:, d])
        return pay, rank

    def mixture_for(field):
        thetas = np.array([cfg.is_tilt * field_relative_direction(om, l, field) for l in lineups])
        return MixtureIS(om, thetas, cfg.is_pi0)

    # Same fields for both estimators; crude draws come from rng_sel exactly as in steps 1-2,
    # importance-sampling draws from their own stream.
    rng_sel = np.random.default_rng(cfg.seed_select)
    rng_is = np.random.default_rng(cfg.seed_is)
    nf, nd = cfg.n_select_fields, cfg.n_select_draws
    pay = np.zeros((K, nf, nd)); rank = np.zeros((K, nf, nd), dtype=int)
    wpay = np.zeros((K, nf, nd)); wtop = np.zeros((K, nf, nd)); w_all = np.zeros((nf, nd))
    for f in range(nf):
        field, _ = fm.generate(rng_sel)
        pts, _ = om.sample(nd, rng_sel)
        pay[:, f], rank[:, f] = play(field, pts)
        pts_is, w, _ = mixture_for(field).sample(nd, rng_is)
        p_is, r_is = play(field, pts_is)
        wpay[:, f] = p_is * w
        wtop[:, f] = (r_is <= top_k) * w
        w_all[f] = w
    log(f"selection: {nf * nd} contests ({nf} fields x {nd} draws) per estimator, {K} distinct lineups")

    # large crude run, used only to check the estimates and to name the truly best candidate
    rng_truth = np.random.default_rng(cfg.seed_is + 1)
    ntf, ntd = (20, 50) if quick else (cfg.n_truth_fields, cfg.n_truth_draws)
    truth_pf = np.zeros((K, ntf))
    for f in range(ntf):
        field, _ = fm.generate(rng_truth)
        pts, _ = om.sample(ntd, rng_truth)
        truth_pf[:, f] = play(field, pts)[0].mean(axis=1)
    log(f"truth run: {ntf * ntd} crude contests ({ntf} fields x {ntd} draws)")

    def est(per_field):                       # mean and SE clustered by field
        return per_field.mean(axis=-1), per_field.std(axis=-1, ddof=1) / np.sqrt(per_field.shape[-1])

    pf_crude, pf_is = pay.mean(axis=2), wpay.mean(axis=2)            # [K, nf]
    m_c, se_c = est(pf_crude)
    m_i, se_i = est(pf_is)
    m_t, se_t = est(truth_pf)
    # Payouts are driven by rare big wins, so a crude SE from only nf fields is itself
    # unreliable (a sample with few big wins understates both the mean and its SE). With the
    # same draws per field, the large run gives a much better crude SE for nf fields:
    se_c_big = se_t * np.sqrt(ntf / nf) if ntd == nd else np.full(K, np.nan)
    sel = pd.DataFrame({
        "lineup": keys,
        "exp_payout": m_c, "se": se_c, "se_from_truth_run": se_c_big,
        "exp_payout_is": m_i, "se_is": se_i,
        "truth_payout": m_t, "truth_se": se_t,
        "var_reduction": se_c_big ** 2 / se_i ** 2,                   # crude SE from the large run
        "var_reduction_same_run": se_c ** 2 / se_i ** 2,              # both SEs from 50 fields
        "z_is_vs_truth": (m_i - m_t) / np.sqrt(se_i ** 2 + se_t ** 2),
        "z_crude_vs_truth": (m_c - m_t) / np.sqrt(se_c_big ** 2 + se_t ** 2),
        "z_crude_vs_truth_own_se": (m_c - m_t) / np.sqrt(se_c ** 2 + se_t ** 2),
        "p_cash": (rank <= n_paid).mean(axis=(1, 2)),
        "p_top1": (rank <= n_top1).mean(axis=(1, 2)),
        "p_top01": (rank <= top_k).mean(axis=(1, 2)),
        "p_top01_is": wtop.mean(axis=(1, 2)),
    })
    sel["roi"] = sel["exp_payout"] / cfg.entry_fee - 1
    sel["roi_is"] = sel["exp_payout_is"] / cfg.entry_fee - 1
    sel["truth_roi"] = sel["truth_payout"] / cfg.entry_fee - 1
    X = np.zeros((K, len(mu)))
    np.put_along_axis(X, lineups, 1.0, axis=1)
    sel["proj"] = X @ mu
    sel["sd"] = np.sqrt(np.einsum("kp,pq,kq->k", X, Sigma, X))
    sel["cov_G"] = X @ sigma_dG
    sel["ucvar_vs_G"] = mean_cvar_values(lineups, mu, D, G, 1.0, a)
    sel["has_stack"] = lineup_has_stack(lineups, slate)
    sel["players"] = ["; ".join(slate.loc[l, "name"]) for l in lineups]
    cand = cand.merge(sel, on="lineup", how="left")

    # importance-sampling checks
    w_pf = w_all.mean(axis=1)
    w_m, w_se = w_pf.mean(), w_pf.std(ddof=1) / np.sqrt(nf)
    check("IS weights average 1", abs(w_m - 1) < 3 * w_se, f"mean {w_m:.4f} (SE {w_se:.4f})")
    ess = (w_all.sum(axis=1) ** 2 / (w_all ** 2).sum(axis=1)) / nd
    check("IS estimates agree with the large crude run (all |z| < 3)",
          (sel["z_is_vs_truth"].abs() < 3).all(),
          f"max |z| {sel['z_is_vs_truth'].abs().max():.2f} over {K} lineups")
    check("crude estimates agree with the large crude run (all |z| < 3, crude SE from the large run)",
          (sel["z_crude_vs_truth"].abs() < 3).all(),
          f"max |z| {sel['z_crude_vs_truth'].abs().max():.2f}; with the crude run's own SE "
          f"{sel['z_crude_vs_truth_own_se'].abs().max():.2f}")
    log(f"IS: effective sample size {ess.mean():.2f} of draws (min field {ess.min():.2f}); "
        f"variance reduction median {sel['var_reduction'].median():.2f}x, "
        f"range {sel['var_reduction'].min():.2f}x to {sel['var_reduction'].max():.2f}x")

    # each method's lambda* = the candidate with the highest estimated expected payout,
    # once with crude Monte Carlo (the paper) and once with importance sampling (extension ii)
    idx = {k: i for i, k in enumerate(keys)}
    chosen = []
    for estimator, col, pf in (("crude MC", "exp_payout", pf_crude), ("IS", "exp_payout_is", pf_is)):
        for m, g in cand.groupby("method", sort=False):
            best = g.loc[g[col].idxmax()]
            truth_best = g.loc[g["truth_payout"].idxmax()]
            name = m if estimator == "crude MC" else f"{m} + IS"
            chosen.append({"strategy": name, "method": m, "estimator": estimator,
                           "lambda_star": best["lambda"], "lineup": best["lineup"],
                           "estimate": best[col], "estimate_se": best["se" if col == "exp_payout" else "se_is"],
                           "picked_truth_best": best["truth_payout"] == truth_best["truth_payout"],
                           "regret_vs_truth_best": truth_best["truth_payout"] - best["truth_payout"]})
    chosen.append({"strategy": "Max projection", "method": "Max projection", "estimator": "",
                   "lambda_star": np.nan, "lineup": key(b1), "estimate": sel.loc[idx[key(b1)], "exp_payout"],
                   "estimate_se": sel.loc[idx[key(b1)], "se"], "picked_truth_best": np.nan,
                   "regret_vs_truth_best": np.nan})
    chosen = pd.DataFrame(chosen).merge(
        sel[["lineup", "truth_payout", "truth_se", "truth_roi", "p_cash", "p_top1", "p_top01", "proj",
             "sd", "has_stack", "players"]], on="lineup", how="left")
    cand["chosen_crude"] = [any((c["method"] == m) & (c["estimator"] == "crude MC") & (c["lineup"] == l)
                                for _, c in chosen.iterrows()) for m, l in zip(cand["method"], cand["lineup"])]
    cand["chosen_is"] = [any((c["method"] == m) & (c["estimator"] == "IS") & (c["lineup"] == l)
                             for _, c in chosen.iterrows()) for m, l in zip(cand["method"], cand["lineup"])]

    cand.to_csv(OUT / "candidates.csv", index=False)
    chosen.to_csv(OUT / "selection.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
    json.dump({"quick": quick, "scores": scores, "n_opponents": O, "payout": cfg.payout,
               "first_prize": float(contest.pay[0]), "places_paid": n_paid, **field_stats,
               "generation_scenarios": int(len(G)), "selection_contests": int(nf * nd),
               "truth_contests": int(ntf * ntd),
               "mv_lambda_grid": list(cfg.mv_lambda_grid),
               "cvar_lambda_grid": list(cfg.cvar_lambda_grid), "cvar_alpha": a,
               "cvar_random_starts": cfg.cvar_random_starts, "G_mean": float(G.mean()),
               "is_tilt": cfg.is_tilt, "is_pi0": cfg.is_pi0, "is_mean_weight": float(w_m),
               "is_ess_frac": float(ess.mean()),
               "is_var_reduction_median": float(sel["var_reduction"].median()),
               "checks_passed": int(sum(c["passed"] for c in checks)), "checks_total": len(checks)},
              open(OUT / "run_info.json", "w"), indent=2)

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60):
        print(sel[["proj", "exp_payout", "se", "exp_payout_is", "se_is", "var_reduction",
                   "truth_payout", "truth_se", "z_is_vs_truth"]].round(3).to_string())
        print(chosen[["strategy", "lambda_star", "estimate", "estimate_se", "truth_payout", "truth_se",
                      "picked_truth_best", "regret_vs_truth_best", "proj"]].round(3).to_string(index=False))
        for _, c in chosen.iterrows():
            print(f"{c['strategy']:30s} {c['players']}")
    log(f"done: {sum(c['passed'] for c in checks)}/{len(checks)} checks passed")


def default_folder(scores: str, opponents: int = None, payout: str = "powerlaw") -> str:
    """results_<scores>, with _mme for the real payout table and _<O/1000>k for a
    field size other than the default."""
    base = "results_lognormal" if scores == "lognormal" else "results_normal"
    if payout != Config().payout:
        base += "_mme"
    if opponents and opponents != Config().n_opponents:
        base += f"_{opponents // 1000}k"
    return base


def is_pilot(out: Path):
    """Pilot run (own random stream) that chose the IS settings in Config: for each shift
    direction, tilt size t and untilted share pi0, the variance reduction of the payout
    estimate for every candidate in results_lognormal/candidates.csv, at equal draws."""
    cfg = Config()
    slate = build_slate(cfg.n_teams, cfg.seed_slate)
    om = OutcomeModel(slate, build_correlation(slate))
    fm = FieldModel(slate, cfg)
    cand = pd.read_csv(out / "candidates.csv")
    L = unique_lineups([np.array(k.split(), int) for k in cand["lineup"]])
    contest = Contest(cfg, cfg.n_opponents + 1)
    g = om.grad0

    def own_direction(lineup, field):
        a = np.zeros(om.P); a[lineup] = g[lineup]
        return om.R @ a / np.sqrt(a @ om.R @ a)

    def pays(field, pts):
        F, S = lineup_scores(pts, field), lineup_scores(pts, L)
        return np.array([contest.evaluate(np.sort(F[:, d]), S[:, d])[0] for d in range(len(pts))]).T

    configs = [(dname, t, p) for dname in ("own players", "own minus field")
               for t in (1.5, 2.0, 2.5, 3.0) for p in (0.2, 0.5)]
    rng = np.random.default_rng(cfg.seed_is + 2)
    nf, nd = 30, 300
    crude, isv, ess = [], {c: [] for c in configs}, {c: [] for c in configs}
    for f in range(nf):
        field, _ = fm.generate(rng)
        crude.append(pays(field, om.sample(nd, rng)[0]))
        for c in configs:
            dfun = own_direction if c[0] == "own players" else (lambda l, fl: field_relative_direction(om, l, fl))
            mix = MixtureIS(om, np.array([c[1] * dfun(l, field) for l in L]), c[2])
            pts, w, _ = mix.sample(nd, rng)
            isv[c].append(pays(field, pts) * w)
            ess[c].append(w.sum() ** 2 / (w ** 2).sum() / nd)
        log(f"pilot field {f + 1}/{nf}")
    cr = np.concatenate(crude, axis=1)
    rows = []
    for c in configs:
        vr = cr.var(axis=1) / np.concatenate(isv[c], axis=1).var(axis=1)
        rows.append({"direction": c[0], "tilt": c[1], "pi0": c[2],
                     "var_reduction_geomean": float(np.exp(np.log(vr).mean())),
                     "var_reduction_min": float(vr.min()), "var_reduction_max": float(vr.max()),
                     "ess_frac": float(np.mean(ess[c]))})
    df = pd.DataFrame(rows)
    df.to_csv(out / "is_pilot.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scores", choices=("lognormal", "normal"), default="lognormal")
    ap.add_argument("--out", default=None,
                    help="output folder (default results_lognormal, or results_normal)")
    ap.add_argument("--exact-check", action="store_true",
                    help="also run the slow exact mean-CVaR MILP (4 min per lambda, 3 lambdas)")
    ap.add_argument("--is-pilot", action="store_true",
                    help="only rerun the pilot that chose the IS settings (needs candidates.csv; ~3 min)")
    ap.add_argument("--opponents", type=int, default=None,
                    help="field size O (default 10,000 from Config); other sizes get their own folder")
    ap.add_argument("--payout", choices=("powerlaw", "mme2017"), default="powerlaw",
                    help="payout table; mme2017 = real 2017 Millionaire Maker (own folder, _mme)")
    a = ap.parse_args()
    out = a.out or default_folder(a.scores, a.opponents, a.payout)
    if a.is_pilot:
        is_pilot(Path(__file__).parent / out)
    else:
        main(a.quick, out, a.exact_check, a.scores, a.opponents, a.payout)
