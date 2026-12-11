from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import chi2, rankdata

Vector = NDArray[np.float64]
IntVector = NDArray[np.int64]


def vector(data: ArrayLike, name: str) -> Vector:
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != 1 or not len(array):
        raise ValueError(f"{name} must be a nonempty vector")
    if not np.isfinite(array).all():
        raise ValueError(f"Nonfinite {name}")
    return array


def outcomes(data: ArrayLike) -> IntVector:
    labels = vector(data, "outcomes")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("A verified outcome must be zero or one")
    return labels.astype(np.int64)


def pairs(labels: ArrayLike, scores: ArrayLike) -> tuple[IntVector, Vector]:
    y = outcomes(labels)
    x = vector(scores, "scores")
    if len(y) != len(x):
        raise ValueError("Outcome and score counts differ")
    return y, x


def prevalence_counts(y: IntVector) -> tuple[int, int]:
    positive = int(y.sum())
    negative = len(y) - positive
    if min(positive, negative) == 0:
        raise ValueError("Discrimination requires both outcome groups")
    return positive, negative


def concordance(y: IntVector, x: Vector) -> float:
    positive, negative = prevalence_counts(y)
    ranks = rankdata(x)
    total = ranks[y == 1].sum() - positive * (positive + 1) / 2
    return float(total / (positive * negative))


def auc(labels: ArrayLike, scores: ArrayLike) -> float:
    return concordance(*pairs(labels, scores))


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float


def normal_interval(value: float, variance: float, level: float = 0.95, bounded: bool = False) -> Interval:
    if variance < 0 or not 0 < level < 1:
        raise ValueError("Invalid interval arguments")
    half = NormalDist().inv_cdf((1 + level) / 2) * math.sqrt(variance)
    lower, upper = value - half, value + half
    if bounded:
        lower, upper = max(0, lower), min(1, upper)
    return Interval(value, lower, upper)


def wilson(events: int, size: int, level: float = 0.95) -> Interval:
    if not 0 <= events <= size or size <= 0 or not 0 < level < 1:
        raise ValueError("Invalid proportion or interval level")
    z = NormalDist().inv_cdf((1 + level) / 2)
    p = events / size
    divisor = 1 + z**2 / size
    centre = (p + z**2 / (2 * size)) / divisor
    half = z * math.sqrt(p * (1 - p) / size + z**2 / (4 * size**2)) / divisor
    return Interval(p, max(0, centre - half), min(1, centre + half))


def hanley_variance(area: float, positive: int, negative: int) -> float:
    if not 0 <= area <= 1 or min(positive, negative) < 1:
        raise ValueError("Invalid rank area or case counts")
    q1 = area / (2 - area)
    q2 = 2 * area**2 / (1 + area)
    numerator = area * (1 - area) + (positive - 1) * (q1 - area**2) + (negative - 1) * (q2 - area**2)
    return max(0, numerator / (positive * negative))


def hanley_interval(labels: ArrayLike, scores: ArrayLike) -> Interval:
    y, x = pairs(labels, scores)
    area = concordance(y, x)
    return normal_interval(area, hanley_variance(area, *prevalence_counts(y)), bounded=True)


def placements(positive_scores: Vector, negative_scores: Vector) -> tuple[Vector, Vector]:
    ordered_negatives = np.sort(negative_scores)
    ordered_positives = np.sort(positive_scores)
    left = np.searchsorted(ordered_negatives, positive_scores, side="left")
    right = np.searchsorted(ordered_negatives, positive_scores, side="right")
    positive = (left + right) / (2 * len(negative_scores))
    left = np.searchsorted(ordered_positives, negative_scores, side="left")
    right = np.searchsorted(ordered_positives, negative_scores, side="right")
    negative = 1 - (left + right) / (2 * len(positive_scores))
    return positive, negative


@dataclass(frozen=True)
class PairedContrast:
    interval: Interval
    variance: float
    p_value: float


def delong(labels: ArrayLike, first: ArrayLike, second: ArrayLike) -> PairedContrast:
    y, a = pairs(labels, first)
    _, b = pairs(y, second)
    positive, negative = prevalence_counts(y)
    if min(positive, negative) < 2:
        raise ValueError("Paired variance needs two observations in each outcome group")
    a_pos, a_neg = placements(a[y == 1], a[y == 0])
    b_pos, b_neg = placements(b[y == 1], b[y == 0])
    diff_pos = a_pos - b_pos
    diff_neg = a_neg - b_neg
    difference = float(diff_pos.mean())
    variance = float(diff_pos.var(ddof=1) / positive + diff_neg.var(ddof=1) / negative)
    if variance:
        p_value = math.erfc(abs(difference) / math.sqrt(2 * variance))
    else:
        p_value = float(difference == 0)
    return PairedContrast(normal_interval(difference, variance), variance, p_value)


@dataclass(frozen=True)
class RocPoint:
    threshold: float | None
    fp_rate: float
    tp_rate: float


def roc_points(labels: ArrayLike, scores: ArrayLike) -> list[RocPoint]:
    y, x = pairs(labels, scores)
    positive, negative = prevalence_counts(y)
    order = np.argsort(-x, kind="stable")
    ranked = x[order]
    cumulative = np.cumsum(y[order])
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    result = [RocPoint(None, 0, 0)]
    for stop in ends:
        tp = int(cumulative[stop])
        fp = int(stop + 1 - tp)
        result.append(RocPoint(float(ranked[stop]), fp / negative, tp / positive))
    return result


@dataclass(frozen=True)
class Resampling:
    first: Interval
    second: Interval | None
    difference: Interval | None
    usable: int
    attempted: int


def empirical_interval(estimate: float, draws: Sequence[float], level: float) -> Interval:
    if not draws or not 0 < level < 1:
        raise ValueError("Percentile interval needs usable resamples")
    alpha = (1 - level) / 2
    lower, upper = np.quantile(draws, [alpha, 1 - alpha])
    return Interval(estimate, float(lower), float(upper))


def stratified_bootstrap(
    labels: ArrayLike,
    first: ArrayLike,
    sites: Sequence[str],
    second: ArrayLike | None = None,
    replicates: int = 2000,
    seed: int = 71,
    level: float = 0.95,
) -> Resampling:
    y, a = pairs(labels, first)
    second_scores = None if second is None else pairs(y, second)[1]
    if len(sites) != len(y) or replicates < 1:
        raise ValueError("Invalid site strata or replicate count")
    strata = np.asarray(sites)
    groups = [np.flatnonzero(strata == site) for site in np.unique(strata)]
    generator = np.random.default_rng(seed)
    area = concordance(y, a)
    first_draws: list[float] = []
    second_draws: list[float] = []
    differences: list[float] = []
    for _ in range(replicates):
        index = np.concatenate([generator.choice(group, len(group), replace=True) for group in groups])
        sample = y[index]
        if np.min(sample) == np.max(sample):
            continue
        first_value = concordance(sample, a[index])
        first_draws.append(first_value)
        if second_scores is not None:
            second_value = concordance(sample, second_scores[index])
            second_draws.append(second_value)
            differences.append(first_value - second_value)
    first_ci = empirical_interval(area, first_draws, level)
    second_ci = None
    contrast = None
    if second_scores is not None:
        other = concordance(y, second_scores)
        second_ci = empirical_interval(other, second_draws, level)
        contrast = empirical_interval(area - other, differences, level)
    return Resampling(first_ci, second_ci, contrast, len(first_draws), replicates)


@dataclass(frozen=True)
class SiteSynthesis:
    pooled: Interval
    q: float
    degrees: int
    i_squared: float
    tau_squared: float
    p_value: float
    weights: tuple[float, ...]


def random_effects(estimates: ArrayLike, variances: ArrayLike) -> SiteSynthesis:
    x = vector(estimates, "site estimates")
    v = vector(variances, "site variances")
    if len(x) != len(v) or len(x) < 2 or np.min(v) <= 0:
        raise ValueError("Synthesis requires two or more positive-variance sites")
    fixed = 1 / v
    mean = float(np.average(x, weights=fixed))
    q = float(np.sum(fixed * (x - mean) ** 2))
    degrees = len(x) - 1
    correction = fixed.sum() - np.sum(fixed**2) / fixed.sum()
    tau = max(0.0, float((q - degrees) / correction))
    weights = 1 / (v + tau)
    pooled = float(np.average(x, weights=weights))
    interval = normal_interval(pooled, float(1 / weights.sum()), bounded=True)
    i_squared = max(0.0, (q - degrees) / q) if q > 0 else 0.0
    return SiteSynthesis(
        interval, q, degrees, i_squared, tau, float(chi2.sf(q, degrees)), tuple(weights / weights.sum())
    )


def primary_endpoints(
    area: float, paired: Interval, target: float = 0.880, margin: float = 0.035
) -> dict[str, bool]:
    if not 0 < margin < 1 or not 0 <= area <= 1:
        raise ValueError("Invalid discrimination criterion")
    discrimination = area >= target
    equivalent = paired.lower >= -margin and paired.upper <= margin
    return {
        "discrimination": discrimination,
        "within_margin": equivalent,
        "joint": discrimination and equivalent,
    }
