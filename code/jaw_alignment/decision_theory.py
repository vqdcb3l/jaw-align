from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .calibration import Boundaries
from .discrimination import Vector, vector


def information_limit(conditional_information: float) -> float:
    if not math.isfinite(conditional_information) or conditional_information < 0:
        raise ValueError("Information must be finite and measured in nats")
    return math.sqrt(2 * conditional_information)


def conditional_information(joint: ArrayLike) -> float:
    law = np.asarray(joint, dtype=np.float64)
    if law.ndim != 3 or min(law.shape) < 1:
        raise ValueError("Supply counts on image stratum, outcome and report category")
    if not np.isfinite(law).all() or np.min(law) < 0 or law.sum() <= 0:
        raise ValueError("Invalid joint histogram")
    p = law / law.sum()
    image = p.sum(axis=(1, 2), keepdims=True)
    image_outcome = p.sum(axis=2, keepdims=True)
    image_report = p.sum(axis=1, keepdims=True)
    mask = p > 0
    numerator = (p * image)[mask]
    denominator = (image_outcome * image_report)[mask]
    return max(0.0, float(np.sum(p[mask] * np.log(numerator / denominator))))


@dataclass(frozen=True)
class Costs:
    expedited: float
    missed: float
    review: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) and v > 0 for v in (self.expedited, self.missed, self.review)):
            raise ValueError("Action costs must be positive")
        if self.review >= self.expedited:
            raise ValueError("Appendix A requires review to cost less than expedited action")

    def printed_cutoffs(self, prevalence: float) -> Boundaries:
        if not 0 < prevalence < 1:
            raise ValueError("Prevalence must lie inside the unit interval")

        def threshold(cost: float) -> float:
            kappa = cost / (cost + self.missed)
            weighted = kappa * (1 - prevalence)
            return weighted / (weighted + prevalence)

        return Boundaries(threshold(self.review), threshold(self.expedited))

    def routine_bound(self) -> float:
        return self.expedited / (self.expedited + self.missed)

    def conditional_risks(self, posterior: float) -> tuple[float, float, float]:
        if not 0 <= posterior <= 1:
            raise ValueError("Invalid posterior")
        return (self.missed * posterior, self.review, self.expedited * (1 - posterior))


def distribution_gap(site_histograms: ArrayLike, site_weights: ArrayLike) -> tuple[float, float]:
    frequencies = np.asarray(site_histograms, dtype=np.float64)
    weights = vector(site_weights, "site weights")
    if frequencies.ndim != 2 or frequencies.shape[0] != len(weights):
        raise ValueError("Expected one histogram row per institution")
    if not np.isfinite(frequencies).all() or np.min(frequencies) < 0 or np.min(weights) <= 0:
        raise ValueError("Invalid binned distributions or weights")
    masses = frequencies.sum(axis=1, keepdims=True)
    if np.min(masses) <= 0:
        raise ValueError("Site histograms must have positive mass")
    sites = frequencies / masses
    pooled: Vector = np.average(sites, axis=0, weights=weights)
    divergences = []
    for site in sites:
        present = site > 0
        divergences.append(float(np.sum(site[present] * np.log(site[present] / pooled[present]))))
    mean = max(0.0, float(np.mean(divergences)))
    return mean, 2 * math.sqrt(2 * mean)


def appendix_noise_expression(radius: float, classes: int, delta: float, sigma: float) -> float:
    if radius <= 0 or classes < 1 or not 0 < delta < 1 or sigma <= 0:
        raise ValueError("Invalid parameters in the printed single-release expression")
    return radius * math.sqrt(2 * classes * math.log(1 / delta)) / sigma
