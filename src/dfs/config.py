"""Default parameters for the whole pipeline (run_methods.py, run_experiments.py)."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # --- slate ---
    n_teams: int = 8                      # 4 games
    salary_cap: int = 50_000
    lineup_size: int = 9

    # --- opponent field (Haugh & Singal Alg. 1) ---
    n_opponents: int = 10_000             # O
    stack_prob: float = 0.35              # q (paper's top-heavy estimate)
    dirichlet_kappa: float = 200.0        # concentration: larger = more predictable ownership
    salary_floor_frac: float = 0.98       # B_lb / B
    own_beta_proj: float = 0.8            # ownership weight on standardized projection
    own_beta_salary: float = -0.8         # ownership weight on standardized salary (paper: cost feature)
    flex_pos_weights: dict = field(default_factory=lambda: {"RB": 0.45, "WR": 0.45, "TE": 0.10})

    # --- contest ---
    payout: str = "powerlaw"              # or "mme2017": real 2017 Millionaire Maker table (contest.py)
    entry_fee: float = 1.0
    rake: float = 0.15
    paid_frac: float = 0.20               # powerlaw only: top 20% cash
    min_cash: float = 2.0                 # powerlaw only
    first_place_frac: float = 0.10        # powerlaw only: 1st place ~ 10% of the pool

    # --- steps 1-2: candidate lineups (run_methods.py) ---
    n_gen_fields: int = 20                # generation scenarios: fields x draws
    n_gen_draws: int = 50
    mv_lambda_grid: tuple = tuple(round(0.01 * i, 2) for i in range(21))   # paper: 0, 0.01, ..., 0.20
    cvar_lambda_grid: tuple = tuple(round(0.1 * i, 1) for i in range(11))  # 0, 0.1, ..., 1.0
    cvar_alpha: float = 0.95              # U-CVaR tail for candidate generation
    cvar_random_starts: int = 60          # random restarts of the mean-upside-CVaR ascent

    # --- step 3: selection by crude MC and importance sampling (run_methods.py) ---
    n_select_fields: int = 50             # selection: fields x draws contests
    n_select_draws: int = 100
    is_tilt: float = 2.0                  # shift size t, in SDs of our score minus the field average
    is_pi0: float = 0.2                   # share of draws from the untilted model (chosen by --is-pilot)
    n_truth_fields: int = 400             # check run: large crude run used to verify the estimates
    n_truth_draws: int = 100

    # --- step 4: experiments (run_experiments.py) ---
    n_test_fields: int = 400              # A: out-of-sample test contests = fields x draws
    n_test_draws: int = 100
    n_field_lineup_baseline: int = 200    # A: typical field lineups per test field
    n_rep_selections: int = 50            # B: independent repeats of the selection step
    rep_budget_fields: tuple = (5, 10, 20)  # B: selection budgets, in fields of n_select_draws draws

    # --- seeds (separate streams for each stage) ---
    seed_slate: int = 553
    seed_gen: int = 1001
    seed_select: int = 2002
    seed_test: int = 3003
    seed_is: int = 4004

    @property
    def salary_floor(self) -> float:
        return self.salary_floor_frac * self.salary_cap
