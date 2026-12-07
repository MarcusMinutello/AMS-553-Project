"""Lineup MILP template (scipy.optimize.milp / HiGHS) and lineup scoring helpers.

DraftKings NFL roster: QB, 2 RB, 3 WR, TE, FLEX (RB/WR/TE), DST; salary <= cap.
"""
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from .config import Config


class LineupMILP:
    def __init__(self, slate: pd.DataFrame, cfg: Config):
        self.slate = slate
        self.cfg = cfg
        P = len(slate)
        pos = slate["pos"].to_numpy()
        sal = slate["salary"].to_numpy(float)
        rows, lo, hi = [], [], []

        def add(a, l, h):
            rows.append(a); lo.append(l); hi.append(h)

        one = lambda m: m.astype(float)
        add(np.ones(P), cfg.lineup_size, cfg.lineup_size)
        add(one(pos == "QB"), 1, 1)
        add(one(pos == "DST"), 1, 1)
        add(one(pos == "RB"), 2, 3)
        add(one(pos == "WR"), 3, 4)
        add(one(pos == "TE"), 1, 2)
        add(sal, 0, cfg.salary_cap)
        self.base = (np.array(rows), np.array(lo, float), np.array(hi, float))   # roster + cap rows
        self.P = P

    def solve(self, c: np.ndarray) -> np.ndarray:
        """Maximize c'x over valid lineups. Returns sorted pids of the chosen lineup."""
        A, lo, hi = self.base
        res = milp(-np.asarray(c, float), constraints=[LinearConstraint(A, lo, hi)],
                   integrality=np.ones(self.P), bounds=Bounds(0, 1))
        if res.x is None:
            raise RuntimeError(f"MILP failed: {res.message}")
        return np.sort(np.flatnonzero(res.x > 0.5))


def unique_lineups(lineups) -> np.ndarray:
    return np.unique(np.array([np.sort(l) for l in lineups]), axis=0)


def lineup_scores(points: np.ndarray, lineups: np.ndarray) -> np.ndarray:
    """points [n, P], lineups [K, 9] -> scores [K, n] (same summation order everywhere)."""
    return points[:, lineups].sum(axis=-1).T
