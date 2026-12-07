"""Importance sampling in the latent Gaussian space of player scores (report section 4).

MixtureIS, a defensive mixture of mean-shifted normals, estimates the expected payout
of many candidate lineups at once from one set of weighted draws.
"""
import numpy as np
from scipy.special import logsumexp


def field_relative_direction(om, lineup, field) -> np.ndarray:
    """Unit shift direction that raises our lineup's score relative to the average
    field lineup. a = d(our score)/dZ - d(mean field score)/dZ at Z = 0; moving Z's
    mean by t * R a / sqrt(a' R a) raises the linearized gap a'Z by t standard deviations."""
    g = om.grad0
    a = -np.bincount(np.asarray(field).ravel(), minlength=om.P) / len(field) * g
    a[lineup] += g[lineup]
    return om.R @ a / np.sqrt(a @ om.R @ a)


class MixtureIS:
    """Defensive mixture proposal for the latent Gaussian Z ~ N(0, R):
        q(Z) = pi0 N(0, R) + sum_j (1 - pi0)/J N(theta_j, R).
    The weight p(Z)/q(Z) = 1 / (pi0 + sum_j pi_j exp(theta_j' R^-1 Z - theta_j' R^-1 theta_j / 2))
    is at most 1/pi0, so no draw can dominate, and the estimate of E_p[f(Z)] is
    unbiased for every f at once: one set of draws serves every candidate (common
    random numbers across candidates)."""

    def __init__(self, om, thetas: np.ndarray, pi0: float):
        self.om = om
        self.thetas = np.atleast_2d(thetas)
        J = len(self.thetas)
        self.probs = np.concatenate([[pi0], np.full(J, (1 - pi0) / J)])
        self.A = self.thetas @ om.Rinv                             # [J, P]
        self.c = 0.5 * np.einsum("jp,jp->j", self.A, self.thetas)   # [J]

    def weights(self, Z: np.ndarray) -> np.ndarray:
        log_ratio = Z @ self.A.T - self.c                          # log N(theta_j)/N(0)
        terms = np.column_stack([np.full(len(Z), np.log(self.probs[0])),
                                 np.log(self.probs[1:]) + log_ratio])
        return np.exp(-logsumexp(terms, axis=1))

    def sample(self, n: int, rng: np.random.Generator):
        """Returns (points[n, P], weights[n], component[n]); component 0 is untilted."""
        comp = rng.choice(len(self.probs), size=n, p=self.probs)
        Z = rng.standard_normal((n, self.om.P)) @ self.om.L.T
        Z = Z + np.vstack([np.zeros(self.om.P), self.thetas])[comp]
        return self.om.to_points(Z), self.weights(Z), comp
