from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .discrimination import concordance, empirical_interval
from .scorebook import Score


@dataclass(frozen=True)
class SiteWindow:
    site: str
    period: str
    lesions: tuple[str, ...]
    outcomes: tuple[int, ...]
    probabilities: tuple[float, ...]

    @classmethod
    def collect(cls, site: str, period: str, records: Sequence[Score]) -> SiteWindow:
        rows = sorted(records, key=lambda row: row.lesion)
        if not rows:
            raise ValueError("An empty site period cannot enter a transport comparison")
        if any(row.site != site or row.period != period for row in rows):
            raise ValueError("Period grouping has mixed sites or ascertainment periods")
        return cls(
            site,
            period,
            tuple(r.lesion for r in rows),
            tuple(r.outcome for r in rows),
            tuple(r.probability for r in rows),
        )

    def counts(self) -> dict[str, int]:
        return {"lesions": len(self.lesions), "tumours": sum(self.outcomes)}

    def area(self) -> float | None:
        if len(set(self.outcomes)) != 2:
            return None
        return concordance(np.asarray(self.outcomes), np.asarray(self.probabilities))


def period_cells(
    records: Sequence[Score], periods: tuple[str, str]
) -> dict[str, tuple[SiteWindow, SiteWindow]]:
    earlier, later = periods
    if not earlier or not later or earlier == later:
        raise ValueError("Supply two distinct acquisition periods")
    groups: dict[tuple[str, str], list[Score]] = defaultdict(list)
    for row in records:
        if row.period in periods:
            groups[row.site, row.period].append(row)
    before_sites = {s for s, p in groups if p == earlier}
    after_sites = {s for s, p in groups if p == later}
    if not before_sites or before_sites != after_sites:
        raise ValueError("Both periods must contain the same explicitly selected sites")
    cases = [r.lesion for rs in groups.values() for r in rs]
    if len(cases) != len(set(cases)):
        raise ValueError("Period contrast expects disjoint lesion observations")
    return {
        s: (
            SiteWindow.collect(s, earlier, groups[s, earlier]),
            SiteWindow.collect(s, later, groups[s, later]),
        )
        for s in sorted(before_sites)
    }


def period_contrast(
    records: Sequence[Score],
    periods: tuple[str, str],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    if replicates < 1:
        raise ValueError("A period comparison requires at least one resample")
    cells = period_cells(records, periods)
    by_site = {}
    for site, (early, late) in cells.items():
        a, b = early.area(), late.area()
        by_site[site] = {
            "earlier": {**early.counts(), "auc": a},
            "later": {**late.counts(), "auc": b},
            "later_minus_earlier": b - a if a is not None and b is not None else None,
        }
    pooled_labels = []
    pooled_scores = []
    strata_by_period = []
    for t in (0, 1):
        observations = [cell[t] for cell in cells.values()]
        labels = np.concatenate([np.asarray(cell.outcomes) for cell in observations])
        scores = np.concatenate([np.asarray(cell.probabilities) for cell in observations])
        ends = np.cumsum([len(cell.outcomes) for cell in observations])
        groups = np.split(np.arange(len(labels)), ends[:-1])
        pooled_labels.append(labels)
        pooled_scores.append(scores)
        strata_by_period.append(groups)
    base = [concordance(y, x) for y, x in zip(pooled_labels, pooled_scores, strict=True)]
    generator = np.random.default_rng(seed)
    valid_differences: list[float] = []
    for _ in range(replicates):
        areas = []
        for t, groups in enumerate(strata_by_period):
            sample = np.concatenate([generator.choice(g, size=len(g), replace=True) for g in groups])
            truth = pooled_labels[t][sample]
            if truth.min() == truth.max():
                break
            areas.append(concordance(truth, pooled_scores[t][sample]))
        if len(areas) == 2:
            valid_differences.append(areas[1] - areas[0])
    interval = empirical_interval(base[1] - base[0], valid_differences, 0.95)
    return {
        "earlier": periods[0],
        "later": periods[1],
        "site_periods": by_site,
        "pooled_area_earlier": base[0],
        "pooled_area_later": base[1],
        "later_minus_earlier": asdict(interval),
        "attempted": replicates,
        "usable": len(valid_differences),
        "sampling_unit": "Independent lesions within each fixed site and period",
    }
