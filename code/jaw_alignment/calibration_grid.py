from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import Boundaries, probabilities
from .discrimination import pairs, wilson
from .scorebook import binary_field, bounded_float, table_rows, unique_keys


@dataclass(frozen=True)
class CalibrationGrid:
    thresholds: tuple[float, ...]
    observations: tuple[int, ...]
    tumours: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.thresholds or tuple(sorted(set(self.thresholds))) != self.thresholds:
            raise ValueError("Candidate thresholds must be strictly increasing")
        if not 0 < self.thresholds[0] or not self.thresholds[-1] < 1:
            raise ValueError("Interior calibration thresholds are required")
        if len(self.observations) != len(self.thresholds) + 1 or len(self.tumours) != len(self.observations):
            raise ValueError("Invalid calibration histogram dimensions")
        if any(not 0 <= p <= n for p, n in zip(self.tumours, self.observations, strict=True)):
            raise ValueError("Invalid calibration histogram counts")

    @classmethod
    def local(
        cls, labels: Sequence[int], scores: Sequence[float], thresholds: Sequence[float]
    ) -> CalibrationGrid:
        y, x = pairs(labels, scores)
        probabilities(x)
        bins = np.searchsorted(thresholds, x, side="right")
        counts = np.bincount(bins, minlength=len(thresholds) + 1)
        tumours = np.bincount(bins, weights=y, minlength=len(counts))
        return cls(tuple(thresholds), tuple(map(int, counts)), tuple(map(int, tumours)))

    @classmethod
    def merge(cls, histograms: Sequence[CalibrationGrid]) -> CalibrationGrid:
        if not histograms:
            raise ValueError("No local calibration histograms")
        thresholds = histograms[0].thresholds
        if any(h.thresholds != thresholds for h in histograms):
            raise ValueError("Candidate thresholds differ between sites")
        counts = tuple(map(sum, zip(*(h.observations for h in histograms), strict=True)))
        tumours = tuple(map(sum, zip(*(h.tumours for h in histograms), strict=True)))
        return cls(thresholds, counts, tumours)

    def evaluate(self, boundaries: Boundaries) -> dict[str, Any]:
        low = self.thresholds.index(boundaries.lower) + 1
        high = self.thresholds.index(boundaries.upper) + 1
        sections = (slice(None, low), slice(low, high), slice(high, None))
        total = sum(self.observations)
        positives = sum(self.tumours)
        if total == 0:
            raise ValueError("Empty pooled calibration fold")
        bands: dict[str, dict[str, Any]] = {}
        for name, span in zip(("routine", "review", "expedited"), sections, strict=True):
            n = sum(self.observations[span])
            p = sum(self.tumours[span])
            bands[name] = {
                "size": n,
                "tumours": p,
                "share": n / total,
                "prevalence": asdict(wilson(p, n)) if n else None,
            }
        routine, expedited = bands["routine"], bands["expedited"]
        return {
            "lower": boundaries.lower,
            "upper": boundaries.upper,
            "bands": bands,
            "routine_coverage_met": routine["share"] >= 0.5,
            "routine_residual_met": bool(routine["size"] and routine["tumours"] / routine["size"] <= 0.01),
            "expedited_sensitivity": expedited["tumours"] / positives if positives else None,
        }

    def feasible(self, upper: float) -> list[float]:
        if upper not in self.thresholds:
            raise ValueError("Upper threshold absent from development summaries")
        candidates = []
        for lower in self.thresholds:
            if lower >= upper:
                break
            measured = self.evaluate(Boundaries(lower, upper))
            if measured["routine_coverage_met"] and measured["routine_residual_met"]:
                candidates.append(lower)
        return candidates


def calibration_grid_report(path: Path, thresholds: Sequence[float], upper: float) -> dict[str, Any]:
    rows = table_rows(path, {"site", "lesion", "fold", "probability", "outcome"})
    unique_keys((row["lesion"],) for row in rows)
    sites: dict[str, list[tuple[int, float]]] = {}
    for row in rows:
        if row["fold"] != "validation" or row["site"] not in tuple("ABCDE"):
            raise ValueError("Cutoff analysis accepts local development folds only")
        pair = binary_field(row["outcome"]), bounded_float(row["probability"], 0, 1)
        sites.setdefault(row["site"], []).append(pair)
    grids = [
        CalibrationGrid.local([y for y, _ in site], [x for _, x in site], thresholds)
        for site in sites.values()
    ]
    merged = CalibrationGrid.merge(grids)
    return {
        "sites": sorted(sites),
        "histogram": asdict(merged),
        "feasible_lower_boundaries": merged.feasible(upper),
        "fixed_study_rule": merged.evaluate(Boundaries()),
    }
