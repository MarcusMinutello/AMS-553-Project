"""Top-heavy payout table and contest scoring.

Our lineup is entered as one extra entry against a field of O opponents, so the
contest has O + 1 entries. Ties split the tied prizes evenly.

Two payout structures (cfg.payout):
  "powerlaw": top paid_frac cash, min cash plus a power-law bonus, 1st ~ first_place_frac.
  "mme2017":  the real DraftKings NFL Millionaire Maker table of the 2017 season (Haugh &
              Singal's season), scaled to our contest by percentile: our rank r of N gets the
              share of the real prize pool that went to real ranks ((r-1)M/N, rM/N], where
              M = 321,100 real entries. Shares of the pool by percentile are kept exactly.
"""
import numpy as np
from scipy.optimize import brentq

from .config import Config


# DraftKings NFL Millionaire Maker, 2017: $20 entry, 321,100 entries, $5,555,555 pool
# (13.5% rake), 79,306 places paid. (first place, last place, prize in dollars)
MME_2017_ENTRIES = 321_100
MME_2017 = [(1, 1, 1_000_000), (2, 2, 200_000), (3, 3, 100_000), (4, 4, 50_000), (5, 5, 30_000),
            (6, 6, 20_000), (7, 8, 15_000), (9, 10, 10_000), (11, 15, 7_500), (16, 25, 5_000),
            (26, 50, 3_500), (51, 75, 2_500), (76, 100, 1_500), (101, 150, 1_000), (151, 250, 750),
            (251, 500, 500), (501, 750, 300), (751, 1250, 200), (1251, 2000, 150),
            (2001, 3555, 125), (3556, 6000, 100), (6001, 10500, 80), (10501, 19000, 60),
            (19001, 36500, 40), (36501, 79306, 30)]


def mme2017_table(cfg: Config, n_entries: int) -> np.ndarray:
    """The 2017 Millionaire Maker payouts rescaled to n_entries by percentile (see above)."""
    real = np.zeros(MME_2017_ENTRIES)
    for a, b, v in MME_2017:
        real[a - 1:b] = v
    cum = np.concatenate([[0.0], np.cumsum(real)])                 # payout to real ranks <= x
    x = np.arange(n_entries + 1) * MME_2017_ENTRIES / n_entries
    share = np.diff(np.interp(x, np.arange(MME_2017_ENTRIES + 1), cum)) / cum[-1]
    return n_entries * cfg.entry_fee * (1 - cfg.rake) * share


def payout_table(cfg: Config, n_entries: int) -> np.ndarray:
    if cfg.payout == "mme2017":
        return mme2017_table(cfg, n_entries)
    if cfg.payout != "powerlaw":
        raise ValueError(f"unknown payout {cfg.payout!r}")
    return powerlaw_table(cfg, n_entries)


def powerlaw_table(cfg: Config, n_entries: int) -> np.ndarray:
    """Payout by rank (index 0 = 1st). Top paid_frac cash; min cash for every paid
    rank plus a power-law bonus R(r) = A r^-g calibrated so 1st ~ first_place_frac."""
    pool = n_entries * cfg.entry_fee * (1 - cfg.rake)
    K = int(cfg.paid_frac * n_entries)
    r = np.arange(1, K + 1, dtype=float)
    extra = pool - cfg.min_cash * K
    target_first = cfg.first_place_frac * pool - cfg.min_cash
    # choose g so that A = extra / sum(r^-g) equals target_first
    f = lambda g: extra / np.sum(r ** -g) - target_first
    g = brentq(f, 0.3, 5.0)
    A = extra / np.sum(r ** -g)
    pay = np.zeros(n_entries)
    pay[:K] = cfg.min_cash + A * r ** -g
    return pay


class Contest:
    def __init__(self, cfg: Config, n_entries: int):
        self.pay = payout_table(cfg, n_entries)
        self.cum = np.concatenate([[0.0], np.cumsum(self.pay)])
        self.n_entries = n_entries

    def payout(self, n_better: np.ndarray, n_tied: np.ndarray) -> np.ndarray:
        """Our entry is tied with n_tied field entries and beaten by n_better."""
        lo = n_better
        hi = n_better + n_tied + 1
        return (self.cum[hi] - self.cum[lo]) / (n_tied + 1)

    def evaluate(self, field_sorted: np.ndarray, scores: np.ndarray):
        """field_sorted: sorted field scores [O]; scores: our entries' scores [K].
        Returns (payout, rank) where rank is 1-based (best case among ties)."""
        O = len(field_sorted)
        right = np.searchsorted(field_sorted, scores, side="right")
        left = np.searchsorted(field_sorted, scores, side="left")
        n_better = O - right
        n_tied = right - left
        return self.payout(n_better, n_tied), n_better + 1
