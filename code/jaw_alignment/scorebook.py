from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import (
    Boundaries,
    band_counts,
    calibration_error,
    confusion,
    decision_values,
    probabilities,
    reliability,
    selective_accuracy,
)
from .discrimination import (
    auc,
    delong,
    hanley_interval,
    hanley_variance,
    primary_endpoints,
    random_effects,
    roc_points,
    stratified_bootstrap,
)
from .series import code_value


def table_rows(path: Path, required: set[str], optional: set[str] | None = None) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        fields = set(columns)
        if len(columns) != len(fields) or not required <= fields or fields - required - (optional or set()):
            raise ValueError("CSV headers do not match the requested study table")
        rows = list(reader)
    if not rows:
        raise ValueError("Empty study table")
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("Unexpected number of fields in a study row")
    return rows


def bounded_float(raw: str, low: float, high: float) -> float:
    value = float(raw)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError("Study measurement outside accepted range")
    return value


def binary_field(raw: str) -> int:
    if raw not in {"0", "1"}:
        raise ValueError("Outcome indicator must be 0 or 1")
    return int(raw)


def unique_keys(keys: Iterable[tuple[str, ...]]) -> None:
    seen: set[tuple[str, ...]] = set()
    for key in keys:
        if key in seen:
            raise ValueError("Study observation is duplicated")
        seen.add(key)


@dataclass(frozen=True)
class Score:
    lesion: str
    site: str
    outcome: int
    probability: float
    variant: str
    morphology: str
    diameter: float | None
    insurance: str
    scanner: str
    field: str
    metal: str
    period: str

    @classmethod
    def parse(cls, row: dict[str, str]) -> Score:
        diameter = None
        if row.get("diameter"):
            diameter = bounded_float(row["diameter"], 0, math.inf)
        return cls(
            code_value(row["lesion"]),
            code_value(row["site"]),
            binary_field(row["outcome"]),
            bounded_float(row["probability"], 0, 1),
            code_value(row["variant"]),
            row.get("morphology", ""),
            diameter,
            row.get("insurance", ""),
            row.get("scanner", ""),
            row.get("field", ""),
            row.get("metal", ""),
            row.get("period", ""),
        )

    def context(self) -> tuple[object, ...]:
        return (
            self.site,
            self.outcome,
            self.morphology,
            self.diameter,
            self.insurance,
            self.scanner,
            self.field,
            self.metal,
            self.period,
        )


class ScoreBook:
    def __init__(self, records: Sequence[Score]) -> None:
        if not records:
            raise ValueError("At least one observed score is required")
        self.variants: dict[str, dict[str, Score]] = defaultdict(dict)
        contexts: dict[str, tuple[object, ...]] = {}
        unique_keys((r.variant, r.lesion) for r in records)
        for row in records:
            if contexts.setdefault(row.lesion, row.context()) != row.context():
                raise ValueError("Covariates or clinical endpoint changed between models")
            self.variants[row.variant][row.lesion] = row

    @classmethod
    def read(cls, path: Path) -> ScoreBook:
        required = {"lesion", "site", "outcome", "probability", "variant"}
        covariates = {"morphology", "diameter", "insurance", "scanner", "field", "metal", "period"}
        return cls([Score.parse(r) for r in table_rows(path, required, covariates)])

    def cohort(self, variant: str, sites: Sequence[str] | None = None) -> list[Score]:
        rows = self.variants.get(variant)
        if not rows:
            raise ValueError("Requested variant has no observed scores")
        selected = [rows[k] for k in sorted(rows) if sites is None or rows[k].site in sites]
        if not selected:
            raise ValueError("Requested evaluation sites have no observations")
        return selected

    def matched(
        self, first: str, second: str, sites: Sequence[str] | None = None
    ) -> tuple[list[Score], list[Score]]:
        a, b = self.cohort(first, sites), self.cohort(second, sites)
        if [r.lesion for r in a] != [r.lesion for r in b]:
            raise ValueError("Paired comparison needs identical lesion sets")
        return a, b


def operating_report(
    records: Sequence[Score], boundaries: Boundaries, replicates: int, seed: int
) -> dict[str, Any]:
    labels = [r.outcome for r in records]
    scores = probabilities([r.probability for r in records])
    sites = [r.site for r in records]
    counts = confusion(labels, scores >= boundaries.upper)
    histogram = reliability(labels, scores)
    values: dict[str, Any] = {
        "lesions": len(records),
        "tumours": sum(labels),
        "bands": [asdict(b) for b in band_counts(labels, scores, boundaries)],
        "expedited": asdict(counts),
        "operating": {k: asdict(v) if v else None for k, v in counts.operating().items()},
        "reliability": [asdict(b) for b in histogram],
        "ece": calibration_error(histogram),
        "brier": float(np.mean((scores - labels) ** 2)),
        "coverage": [
            asdict(t)
            for t in selective_accuracy(labels, scores, [1, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50])
        ],
        "decision_curve_fixed_rule": [
            asdict(d) for d in decision_values(counts, [0.20, 0.35, 0.50, 0.65, 0.80])
        ],
    }
    if len(set(labels)) == 2:
        values["bootstrap"] = asdict(
            stratified_bootstrap(labels, scores, sites, replicates=replicates, seed=seed)
        )
        values["hanley_mcneil"] = asdict(hanley_interval(labels, scores))
        values["roc"] = [asdict(p) for p in roc_points(labels, scores)]
    else:
        values["auc_unavailable"] = "Only one outcome class in this stratum"
    return values


def paired_report(
    book: ScoreBook, first: str, second: str, sites: Sequence[str] | None, replicates: int, seed: int
) -> dict[str, Any]:
    a, b = book.matched(first, second, sites)
    labels = [r.outcome for r in a]
    values_a = [r.probability for r in a]
    values_b = [r.probability for r in b]
    resampling = stratified_bootstrap(labels, values_a, [r.site for r in a], values_b, replicates, seed)
    result: dict[str, Any] = {
        "lesions": len(a),
        "first": first,
        "second": second,
        "paired": asdict(resampling),
    }
    if min(sum(labels), len(labels) - sum(labels)) >= 2:
        result["delong"] = asdict(delong(labels, values_a, values_b))
    if (
        first == "full"
        and second == "pooled"
        and {r.site for r in a} == {"F"}
        and resampling.difference is not None
    ):
        result["primary_criteria"] = primary_endpoints(resampling.first.estimate, resampling.difference)
    return result


def grouped_areas(records: Sequence[Score], key: Callable[[Score], str]) -> dict[str, Any]:
    groups: dict[str, list[Score]] = defaultdict(list)
    for row in records:
        groups[key(row) or "unrecorded"].append(row)
    result = {}
    for level, rows in sorted(groups.items()):
        labels = [r.outcome for r in rows]
        scores = [r.probability for r in rows]
        interval = hanley_interval(labels, scores) if len(set(labels)) == 2 else None
        result[level] = {
            "lesions": len(rows),
            "tumours": sum(labels),
            "auc": asdict(interval) if interval else None,
        }
    return result


def subgroup_report(rows: Sequence[Score]) -> dict[str, Any]:
    def size(record: Score) -> str:
        if record.diameter is None:
            return "unrecorded"
        return "under_10_mm" if record.diameter < 10 else "at_least_10_mm"

    fields: dict[str, Callable[[Score], str]] = {
        "site": lambda r: r.site,
        "diameter": size,
        "morphology": lambda r: r.morphology,
        "insurance": lambda r: r.insurance,
        "scanner": lambda r: r.scanner,
        "field": lambda r: r.field,
        "metal": lambda r: r.metal,
        "period": lambda r: r.period,
    }
    groups = {k: grouped_areas(rows, fn) for k, fn in fields.items()}
    site_rows = groups["site"]
    effects: list[float] = []
    variances: list[float] = []
    for value in site_rows.values():
        if value["auc"] is None:
            continue
        n, pos = value["lesions"], value["tumours"]
        area = value["auc"]["estimate"]
        variance = hanley_variance(area, pos, n - pos)
        if variance > 0:
            effects.append(area)
            variances.append(variance)
    return {
        "strata": groups,
        "sites_with_positive_variance": len(variances),
        "random_effects": asdict(random_effects(effects, variances)) if len(effects) >= 2 else None,
    }


def morphology_contrast(book: ScoreBook, first: str, second: str) -> dict[str, Any]:
    a, b = book.matched(first, second)
    groups = sorted({r.morphology for r in a if r.morphology})
    report = {}
    for category in groups:
        indices = [i for i, r in enumerate(a) if r.morphology == category]
        labels = [a[i].outcome for i in indices]
        difference = None
        if len(set(labels)) == 2:
            area_a = auc(labels, [a[i].probability for i in indices])
            area_b = auc(labels, [b[i].probability for i in indices])
            difference = area_a - area_b
        report[category] = {"lesions": len(indices), "difference": difference}
    return report


def subtype_report(path: Path) -> dict[str, Any]:
    rows = table_rows(path, {"lesion", "truth", "candidate", "probability"})
    matrix: dict[str, dict[str, float]] = defaultdict(dict)
    classes: set[str] = set()
    truth: dict[str, str] = {}
    for row in rows:
        lesion = code_value(row["lesion"])
        label = code_value(row["truth"])
        candidate = code_value(row["candidate"])
        if truth.setdefault(lesion, label) != label or candidate in matrix[lesion]:
            raise ValueError("Ambiguous histology record")
        matrix[lesion][candidate] = bounded_float(row["probability"], 0, 1)
        classes.add(candidate)
    if not set(truth.values()).issubset(classes):
        raise ValueError("No score column for reference subtype")
    for distribution in matrix.values():
        if set(distribution) != classes or not math.isclose(sum(distribution.values()), 1.0, abs_tol=1e-5):
            raise ValueError("Incomplete multiclass probability distribution")
    result = {}
    for category in sorted(classes):
        labels = [int(truth[k] == category) for k in matrix]
        scores = [row[category] for row in matrix.values()]
        result[category] = {
            "positive": sum(labels),
            "lesions": len(labels),
            "one_vs_rest": auc(labels, scores) if len(set(labels)) == 2 else None,
        }
    return result
