"""Correlated player outcomes: Gaussian copula, lognormal (default) or normal marginals.

Z ~ MVN(0, R). Lognormal: points_i = exp(m_i + s_i Z_i), where (m_i, s_i) match each
player's projected mean and SD (right-skewed, never negative). Normal: points_i =
mu_i + sd_i Z_i, with the same means, SDs and latent correlations (symmetric). The same
Z gives both, so the two score models share random numbers.
Optional importance sampling: draw Z ~ MVN(theta, R) and return likelihood-ratio weights
phi(Z; 0, R) / phi(Z; theta, R).
"""
import numpy as np
import pandas as pd


class OutcomeModel:
    def __init__(self, slate: pd.DataFrame, R: np.ndarray, marginal: str = "lognormal"):
        if marginal not in ("lognormal", "normal"):
            raise ValueError(f"unknown marginal {marginal!r}")
        self.marginal = marginal
        self.mean = slate["proj"].to_numpy(float)
        self.sd = slate["sd"].to_numpy(float)
        cv2 = (self.sd / self.mean) ** 2
        self.s = np.sqrt(np.log1p(cv2))
        self.m = np.log(self.mean) - 0.5 * self.s ** 2
        self.R = R
        self.L = np.linalg.cholesky(R)
        self.Rinv = np.linalg.inv(R)
        self.P = len(self.mean)
        # d points / dZ at Z = 0 (used for importance-sampling shift directions)
        self.grad0 = self.s * np.exp(self.m) if marginal == "lognormal" else self.sd.copy()

    def to_points(self, Z: np.ndarray) -> np.ndarray:
        if self.marginal == "lognormal":
            return np.exp(self.m + self.s * Z)
        return self.mean + self.sd * Z

    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact mean vector and covariance matrix of player points."""
        if self.marginal == "lognormal":
            mean = np.exp(self.m + 0.5 * self.s ** 2)
            return mean, np.outer(mean, mean) * (np.exp(np.outer(self.s, self.s) * self.R) - 1.0)
        return self.mean.copy(), np.outer(self.sd, self.sd) * self.R

    def sample_z(self, n: int, rng: np.random.Generator, theta=None) -> tuple[np.ndarray, np.ndarray]:
        Z = rng.standard_normal((n, self.P)) @ self.L.T
        if theta is None:
            return Z, np.ones(n)
        Z = Z + theta
        # log LR = -theta' R^-1 Z + 0.5 theta' R^-1 theta
        a = self.Rinv @ theta
        logw = -(Z @ a) + 0.5 * theta @ a
        return Z, np.exp(logw)

    def sample(self, n: int, rng: np.random.Generator, theta=None) -> tuple[np.ndarray, np.ndarray]:
        """Returns (points[n, P], weights[n])."""
        Z, w = self.sample_z(n, rng, theta)
        return self.to_points(Z), w
