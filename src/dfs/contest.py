"""Top-heavy payout table and contest scoring.

Our lineup is entered as one extra entry against a field of O opponents, so the
contest has O + 1 entries. Ties split the tied prizes evenly.
"""
import numpy as np
from scipy.optimize import brentq

from .config import Config


def payout_table(cfg: Config, n_entries: int) -> np.ndarray:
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
