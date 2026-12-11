from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize_scalar
from scipy.special import expit

from .discrimination import Interval, IntVector, Vector, outcomes, pairs, vector, wilson

Route = Literal["routine", "review", "expedited"]


def probabilities(data: ArrayLike) -> Vector:
    values = vector(data, "probabilities")
    if np.min(values) < 0 or np.max(values) > 1:
        raise ValueError("Probability outside unit interval")
    return values


@dataclass(frozen=True)
class Boundaries:
    lower: float = 0.35
    upper: float = 0.65

    def __post_init__(self) -> None:
        if not 0 < self.lower < self.upper < 1:
            raise ValueError("Boundaries must be ordered inside the unit interval")

    def labels(self, raw: ArrayLike) -> IntVector:
        score = probabilities(raw)
        return np.searchsorted([self.lower, self.upper], score, side="right")


@dataclass(frozen=True)
class BandCount:
    name: Route
    lesions: int
    tumours: int
    share: float
    prevalence: Interval | None


def band_counts(labels: ArrayLike, scores: ArrayLike, boundaries: Boundaries) -> tuple[BandCount, ...]:
    y, x = pairs(labels, scores)
    indices = boundaries.labels(x)
    result: list[BandCount] = []
    names: tuple[Route, ...] = ("routine", "review", "expedited")
    for number, name in enumerate(names):
        members = y[indices == number]
        count = len(members)
        tumours = int(members.sum())
        interval = wilson(tumours, count) if count else None
        result.append(BandCount(name, count, tumours, count / len(y), interval))
    return tuple(result)


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    size: int
    positives: int
    score_sum: float

    @property
    def likelihood(self) -> float | None:
        return self.positives / self.size if self.size else None

    @property
    def mean_score(self) -> float | None:
        return self.score_sum / self.size if self.size else None


def reliability(labels: ArrayLike, scores: ArrayLike, bins: int = 10) -> tuple[ReliabilityBin, ...]:
    y, x = pairs(labels, scores)
    probabilities(x)
    if bins < 1:
        raise ValueError("Histogram needs at least one bin")
    edges = np.arange(bins + 1, dtype=float) / bins
    indices = np.searchsorted(edges[1:-1], x, side="right")
    counts = np.bincount(indices, minlength=bins)
    positive = np.bincount(indices, weights=y, minlength=bins)
    total = np.bincount(indices, weights=x, minlength=bins)
    return tuple(
        ReliabilityBin(
            float(edges[i]), float(edges[i + 1]), int(counts[i]), int(positive[i]), float(total[i])
        )
        for i in range(bins)
    )


def pool_reliability(sites: Sequence[Sequence[ReliabilityBin]]) -> tuple[ReliabilityBin, ...]:
    if not sites or not sites[0]:
        raise ValueError("No calibration summaries to pool")
    result = []
    for group in zip(*sites, strict=True):
        edges = {(row.lower, row.upper) for row in group}
        if len(edges) != 1:
            raise ValueError("Local calibration bins disagree")
        ((lower, upper),) = edges
        result.append(
            ReliabilityBin(
                lower,
                upper,
                sum(r.size for r in group),
                sum(r.positives for r in group),
                sum(r.score_sum for r in group),
            )
        )
    return tuple(result)


def calibration_error(bins: Sequence[ReliabilityBin]) -> float:
    total = sum(row.size for row in bins)
    if not total:
        raise ValueError("Expected calibration error needs observations")
    return sum(abs(row.positives - row.score_sum) for row in bins) / total


@dataclass(frozen=True)
class Temperature:
    value: float
    bce_before: float
    bce_after: float
    at_bound: bool

    def transform(self, logits: ArrayLike) -> Vector:
        return np.asarray(expit(vector(logits, "logits") / self.value))


def fit_temperature(
    labels: ArrayLike, logits: ArrayLike, bounds: tuple[float, float] = (0.05, 20.0)
) -> Temperature:
    y, x = pairs(labels, logits)
    if len(set(y)) != 2:
        raise ValueError("Temperature fitting requires both outcome classes on the calibration fold")
    low, high = bounds
    if not 0 < low < high:
        raise ValueError("Invalid temperature range")

    def objective(log_temperature: float) -> float:
        adjusted = x * np.exp(-log_temperature)
        return float(np.mean(np.logaddexp(0, adjusted) - y * adjusted))

    solution = minimize_scalar(objective, bounds=(math.log(low), math.log(high)), method="bounded")
    if not solution.success:
        raise RuntimeError("Temperature fit did not converge")
    candidates = [math.log(low), float(solution.x), math.log(high)]
    if low <= 1 <= high:
        candidates.append(0)
    selected = min(candidates, key=objective)
    value = math.exp(selected)
    return Temperature(
        value, objective(0), objective(selected), math.isclose(value, low) or math.isclose(value, high)
    )


@dataclass(frozen=True)
class Retained:
    requested: float
    fraction: float
    count: int
    correct: int
    accuracy: float


def selective_accuracy(labels: ArrayLike, scores: ArrayLike, coverage: Sequence[float]) -> list[Retained]:
    y, x = pairs(labels, scores)
    probabilities(x)
    order = np.argsort(-np.abs(x - 0.5), kind="stable")
    correct = np.cumsum((x[order] >= 0.5) == y[order])
    result = []
    for fraction in coverage:
        if not 0 < fraction <= 1:
            raise ValueError("Requested coverage must be in (0,1]")
        count = math.ceil(len(y) * fraction)
        successes = int(correct[count - 1])
        result.append(Retained(fraction, count / len(y), count, successes, successes / count))
    return result


@dataclass(frozen=True)
class Counts:
    tp: int
    fp: int
    tn: int
    fn: int

    def operating(self) -> dict[str, Interval | None]:
        denominators = {
            "sensitivity": (self.tp, self.tp + self.fn),
            "specificity": (self.tn, self.tn + self.fp),
            "positive_predictive_value": (self.tp, self.tp + self.fp),
            "negative_predictive_value": (self.tn, self.tn + self.fn),
        }
        return {k: wilson(n, d) if d else None for k, (n, d) in denominators.items()}


def confusion(labels: ArrayLike, calls: ArrayLike) -> Counts:
    y = outcomes(labels)
    decision = outcomes(calls)
    if len(y) != len(decision):
        raise ValueError("Different numbers of decisions and verified outcomes")
    tn, fp, fn, tp = np.bincount(2 * y + decision, minlength=4)
    return Counts(int(tp), int(fp), int(tn), int(fn))


@dataclass(frozen=True)
class DecisionValue:
    threshold: float
    rule: float
    all_cases: float
    no_cases: float


def decision_values(counts: Counts, thresholds: Sequence[float]) -> list[DecisionValue]:
    n = counts.tp + counts.tn + counts.fp + counts.fn
    if n == 0:
        raise ValueError("Net benefit requires at least one verified case")
    prevalence = (counts.tp + counts.fn) / n
    result = []
    for threshold in thresholds:
        if not 0 < threshold < 1:
            raise ValueError("Decision odds require an interior threshold")
        odds = threshold / (1 - threshold)
        net = (counts.tp - counts.fp * odds) / n
        result.append(DecisionValue(threshold, net, prevalence - (1 - prevalence) * odds, 0.0))
    return result


def rule_constraints(
    bins: Sequence[ReliabilityBin], threshold: float, min_share: float = 0.5, max_residual: float = 0.01
) -> dict[str, float | bool | None]:
    if not 0 < threshold < 1 or not 0 <= min_share <= 1 or not 0 <= max_residual <= 1:
        raise ValueError("Invalid calibration service constraint")
    if any(b.lower + 1e-12 < threshold < b.upper - 1e-12 for b in bins):
        raise ValueError("Bin boundaries must include the candidate routine cutoff")
    total = sum(b.size for b in bins)
    if total < 1:
        raise ValueError("Empty development summary")
    routine = [b for b in bins if b.upper <= threshold + 1e-12]
    count = sum(b.size for b in routine)
    prevalence = sum(b.positives for b in routine) / count if count else None
    return {
        "routine_share": count / total,
        "residual_prevalence": prevalence,
        "satisfies_constraints": count / total >= min_share
        and prevalence is not None
        and prevalence <= max_residual,
    }
