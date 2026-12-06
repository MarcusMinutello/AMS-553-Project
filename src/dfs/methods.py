"""Candidate lineups for the paper's method and for our mean-CVaR extension.

Paper (Haugh & Singal 2019, Algorithm 4: top-heavy contest, single entry). For each
lambda in a grid,
    w_lambda = argmax_w  w'mu + lambda * (w' Sigma w - 2 w' sigma_dG),
where mu and Sigma are the mean and covariance of player points and sigma_dG[p] is
Cov(points_p, G), with G the score needed to finish in the top 0.1% of the field.
Because w is binary, the quadratic term is linearized exactly: each correlated pair
x_i x_j becomes a continuous y_ij with McCormick rows (only the rows the sign of its
objective coefficient needs). The best lambda is then chosen by simulated expected
payout (done by the driver, run_methods.py).

Ours (mean-CVaR). For each lambda in a grid,
    w_lambda = argmax_w  (1 - lambda) w'mu + lambda * U-CVaR_alpha(w' delta_s - G_s),
over generation scenarios s, where G_s is the top-0.1% field score in the same
scenario. U-CVaR is the average of the best k = (1 - alpha) S values. Maximizing an
upper-tail average is maximizing a convex function, so it needs a binary z_s per
scenario ("is s in the top k?"). Two solvers:
  * mean_cvar_exact: big-M MILP, exact but slow when S is large.
  * mean_cvar_ascent: fix the current lineup's top-k scenarios, re-solve the lineup
    that is best on exactly those scenarios, repeat. Each step cannot lower the
    objective, so it stops at a local optimum; several starts are used.
"""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, hstack as sp_hstack, vstack as sp_vstack

from .optimize import LineupMILP


# ---------------------------------------------------------------- moments
def lognormal_moments(om) -> tuple[np.ndarray, np.ndarray]:
    """Exact mean and covariance of points = exp(m + s Z), Z ~ N(0, R)."""
    mean = np.exp(om.m + 0.5 * om.s ** 2)
    cov = np.outer(mean, mean) * (np.exp(np.outer(om.s, om.s) * om.R) - 1.0)
    return mean, cov


def cov_with(points: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Sample covariance of each column of points [S, P] with g [S]."""
    pc = points - points.mean(axis=0)
    return pc.T @ (g - g.mean()) / (len(g) - 1)


def tail_k(n_scenarios: int, alpha: float) -> int:
    """Number of scenarios in the upper (1 - alpha) tail; same rule as optimize.upper_cvar."""
    return max(1, int(round((1 - alpha) * n_scenarios)))


def _onehot(P, lineup):
    x = np.zeros(P)
    x[lineup] = 1.0
    return x


# ---------------------------------------------------------------- paper: mean-variance BQP
def mv_objective(lineup, mu, Sigma, sigma_dG, lam) -> float:
    x = _onehot(len(mu), lineup)
    return float(mu @ x + lam * (x @ Sigma @ x - 2 * sigma_dG @ x))


def mv_lineup(lm: LineupMILP, mu, Sigma, sigma_dG, lam: float, tol: float = 1e-9):
    """Paper's Algorithm 4, line 2, solved exactly as a MILP. Returns (lineup, objective)."""
    P = lm.P
    if lam == 0:
        lineup = lm.solve(mu)
        return lineup, mv_objective(lineup, mu, Sigma, sigma_dG, 0.0)
    iu, ju = np.triu_indices(P, 1)
    keep = np.abs(Sigma[iu, ju]) > tol
    iu, ju = iu[keep], ju[keep]
    npair = len(iu)
    c_x = mu + lam * (np.diag(Sigma) - 2 * sigma_dG)      # x_i^2 = x_i
    c_y = 2 * lam * Sigma[iu, ju]
    A, lo, hi = lm.base
    rows = [sp_hstack([csr_matrix(A), csr_matrix((A.shape[0], npair))])]
    r_lo, r_hi = [lo], [hi]
    k = np.arange(npair)
    pos, neg = k[c_y > 0], k[c_y < 0]
    for xi in (iu, ju):          # c_y > 0: y_ij <= x_i and y_ij <= x_j
        M = np.zeros((len(pos), P + npair))
        M[np.arange(len(pos)), xi[pos]] = -1
        M[np.arange(len(pos)), P + pos] = 1
        rows.append(csr_matrix(M)); r_lo.append(np.full(len(pos), -np.inf)); r_hi.append(np.zeros(len(pos)))
    M = np.zeros((len(neg), P + npair))   # c_y < 0: y_ij >= x_i + x_j - 1
    M[np.arange(len(neg)), iu[neg]] = 1
    M[np.arange(len(neg)), ju[neg]] = 1
    M[np.arange(len(neg)), P + neg] = -1
    rows.append(csr_matrix(M)); r_lo.append(np.full(len(neg), -np.inf)); r_hi.append(np.ones(len(neg)))
    cons = LinearConstraint(sp_vstack(rows).tocsr(), np.concatenate(r_lo), np.concatenate(r_hi))
    c = -np.concatenate([c_x, c_y])
    integrality = np.concatenate([np.ones(P), np.zeros(npair)])
    res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(0, 1))
    if res.x is None:
        raise RuntimeError(f"mean-variance MILP failed: {res.message}")
    lineup = np.sort(np.flatnonzero(res.x[:P] > 0.5))
    obj = mv_objective(lineup, mu, Sigma, sigma_dG, lam)
    if abs(obj - (-res.fun)) > 1e-4 * max(1.0, abs(obj)):
        raise RuntimeError(f"linearization mismatch at lambda={lam}: {obj} vs {-res.fun}")
    return lineup, obj


# ---------------------------------------------------------------- ours: mean-CVaR
def mean_cvar_values(lineups, mu, D, G, lam, alpha) -> np.ndarray:
    """(1 - lam) * mean + lam * U-CVaR_alpha(score - G) for each lineup [K, 9]."""
    lineups = np.atleast_2d(lineups)
    X = D[:, lineups].sum(axis=-1).T - G[None, :]          # [K, S]
    k = tail_k(D.shape[0], alpha)
    top = np.partition(X, X.shape[1] - k, axis=1)[:, -k:]
    return (1 - lam) * mu[lineups].sum(axis=1) + lam * top.mean(axis=1)


def mean_cvar_ascent(lm: LineupMILP, mu, D, G, lam, alpha, starts, n_random: int = 0,
                     rng: np.random.Generator | None = None, max_iter: int = 100):
    """Multi-start ascent from the given start lineups, plus n_random restarts that
    begin from the best lineup for a random set of k scenarios.
    Returns (best lineup, objective, iterations used per start)."""
    S = D.shape[0]
    k = tail_k(S, alpha)
    starts = [np.sort(np.asarray(x)) for x in starts]
    for _ in range(n_random):
        T = rng.choice(S, size=k, replace=False)
        starts.append(lm.solve((1 - lam) * mu + lam * D[T].mean(axis=0)))
    best, best_val, iters = None, -np.inf, []
    for x0 in starts:
        cur = x0
        cur_val = mean_cvar_values(cur, mu, D, G, lam, alpha)[0]
        for it in range(1, max_iter + 1):
            X = D[:, cur].sum(axis=1) - G
            T = np.argpartition(X, S - k)[-k:]
            c = (1 - lam) * mu + lam * D[T].mean(axis=0)
            new = lm.solve(c)
            new_val = mean_cvar_values(new, mu, D, G, lam, alpha)[0]
            if new_val <= cur_val + 1e-9:
                break
            cur, cur_val = new, new_val
        iters.append(it)
        if cur_val > best_val:
            best, best_val = cur, cur_val
    return best, float(best_val), iters


def mean_cvar_exact(lm: LineupMILP, mu, D, G, lam, alpha, time_limit: float = 120.0):
    """Big-M MILP, used only to check the ascent method (it rarely proves optimality
    within a few minutes once S is in the hundreds).
    Variables: x [P] binary, z [S] binary, y [S] continuous.
        max (1 - lam) mu'x + (lam / k) sum_s y_s
        y_s <= d_s'x - G_s z_s
        y_s <= U_s z_s              (U_s = max(0, best possible score_s - G_s))
        sum_s z_s = k
    If z_s = 0 the two rows give y_s <= min(d_s'x, 0) = 0; if z_s = 1, y_s <= d_s'x - G_s.
    Scores are non-negative, so the big-M constant G_s is the tightest valid one.
    Returns (lineup, objective, status message, mip_gap); the objective is that of the
    best lineup found, which is optimal only if the status says so."""
    S, P = D.shape
    k = tail_k(S, alpha)
    if lam == 0:
        lineup = lm.solve(mu)
        return lineup, float(mean_cvar_values(lineup, mu, D, G, 0.0, alpha)[0]), "lambda = 0", 0.0
    A, lo, hi = lm.base
    nv = P + 2 * S
    top9 = -np.sort(-D, axis=1)[:, :lm.cfg.lineup_size].sum(axis=1)
    U = np.maximum(0.0, top9 - G)
    I = np.eye(S)
    blocks = [
        (np.hstack([A, np.zeros((A.shape[0], 2 * S))]), lo, hi),
        (np.hstack([-D, np.diag(G), I]), np.full(S, -np.inf), np.zeros(S)),       # y - d'x + G z <= 0
        (np.hstack([np.zeros((S, P)), -np.diag(U), I]), np.full(S, -np.inf), np.zeros(S)),  # y - U z <= 0
        (np.concatenate([np.zeros(P), np.ones(S), np.zeros(S)])[None, :], [k], [k]),
    ]
    Mat = sp_vstack([csr_matrix(b[0]) for b in blocks]).tocsr()
    cons = LinearConstraint(Mat, np.concatenate([np.atleast_1d(b[1]) for b in blocks]),
                            np.concatenate([np.atleast_1d(b[2]) for b in blocks]))
    c = -np.concatenate([(1 - lam) * mu, np.zeros(S), np.full(S, lam / k)])
    integrality = np.concatenate([np.ones(P + S), np.zeros(S)])
    lb = np.concatenate([np.zeros(P + S), np.minimum(-G, 0)])
    ub = np.concatenate([np.ones(P + S), U])
    res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": time_limit})
    if res.x is None:
        return None, -np.inf, res.message, np.nan
    lineup = np.sort(np.flatnonzero(res.x[:P] > 0.5))
    val = float(mean_cvar_values(lineup, mu, D, G, lam, alpha)[0])
    gap = getattr(res, "mip_gap", np.nan)
    return lineup, val, res.message, gap
