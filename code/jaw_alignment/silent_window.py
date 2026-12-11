from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import Boundaries, band_counts
from .discrimination import auc, wilson
from .scorebook import binary_field, bounded_float, table_rows, unique_keys
from .series import code_value


@dataclass(frozen=True)
class Encounter:
    encounter: str
    site: str
    day: int
    probability: float | None
    outcome: int | None
    pathology_day: int | None
    unscored_reason: str
    latency: float | None
    opened: bool | None
    review_hours: float | None
    acknowledged_hours: float | None
    decision_days: float | None
    observed_route: str
    repeat_procedure: bool | None
    harm_grade: int | None
    ascertainment: str

    @property
    def scored(self) -> bool:
        return self.probability is not None

    @property
    def verified(self) -> bool:
        return (
            self.scored
            and self.outcome is not None
            and self.pathology_day is not None
            and self.pathology_day - self.day <= 180
        )

    @classmethod
    def parse(cls, row: dict[str, str]) -> Encounter:
        def number(key: str) -> float | None:
            return bounded_float(row[key], 0, math.inf) if row.get(key) else None

        def flag(key: str) -> bool | None:
            return bool(binary_field(row[key])) if row.get(key) else None

        probability = bounded_float(row["probability"], 0, 1) if row["probability"] else None
        endpoint = binary_field(row["outcome"]) if row["outcome"] else None
        diagnosis = int(row["pathology_day"]) if row["pathology_day"] else None
        day = int(row["day"])
        if day < 0 or (diagnosis is not None and diagnosis < day):
            raise ValueError("Invalid relative study date")
        if (diagnosis is None) != (endpoint is None):
            raise ValueError("Pathology date and outcome must occur together")
        reason = row["unscored_reason"]
        if bool(reason) == (probability is not None):
            raise ValueError("Scored encounters and reason-coded exclusions must be disjoint")
        route = row.get("observed_route", "")
        if route and route not in {"routine", "review", "expedited"}:
            raise ValueError("Invalid observed management route")
        grade = int(row["harm_grade"]) if row.get("harm_grade") else None
        if grade is not None and grade not in {0, 1, 2}:
            raise ValueError("Invalid adjudicated harm grade")
        latency = number("latency_seconds")
        if probability is None and latency is not None:
            raise ValueError("Unscored encounter has a score latency")
        return cls(
            code_value(row["encounter"]),
            code_value(row["site"]),
            day,
            probability,
            endpoint,
            diagnosis,
            reason,
            latency,
            flag("opened"),
            number("review_hours"),
            number("acknowledged_hours"),
            number("decision_days"),
            route,
            flag("repeat_procedure"),
            grade,
            row.get("ascertainment", ""),
        )


def read_window(path: Path) -> list[Encounter]:
    required = {"encounter", "site", "day", "probability", "outcome", "pathology_day", "unscored_reason"}
    optional = {
        "latency_seconds",
        "opened",
        "review_hours",
        "acknowledged_hours",
        "decision_days",
        "observed_route",
        "repeat_procedure",
        "harm_grade",
        "ascertainment",
    }
    rows = [Encounter.parse(row) for row in table_rows(path, required, optional)]
    unique_keys((r.encounter,) for r in rows)
    return sorted(rows, key=lambda r: (r.day, r.encounter))


def distribution(values: Sequence[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    q1, med, q3, p95 = np.quantile(values, [0.25, 0.5, 0.75, 0.95])
    return {"n": len(values), "q1": float(q1), "median": float(med), "q3": float(q3), "p95": float(p95)}


def rate(events: int, denominator: int) -> dict[str, Any]:
    return {
        "events": events,
        "denominator": denominator,
        "interval": asdict(wilson(events, denominator)) if denominator else None,
    }


def historical_route(row: Encounter, rule: Boundaries) -> str:
    if row.probability is None:
        raise ValueError("Unscored encounters have no assigned route")
    if row.probability < rule.lower:
        return "routine"
    if row.probability < rule.upper:
        return "review"
    return "expedited"


def operational(rows: Sequence[Encounter], rule: Boundaries) -> dict[str, Any]:
    scored = [r for r in rows if r.scored]
    verified = [r for r in rows if r.verified]
    alerts = [r for r in scored if historical_route(r, rule) == "expedited"]
    opened = [r.opened for r in scored if r.opened is not None]
    ack = [r.acknowledged_hours for r in alerts if r.acknowledged_hours is not None]
    concordant = [r for r in verified if r.observed_route]
    scores = [r.probability for r in verified if r.probability is not None]
    outcomes = [r.outcome for r in verified if r.outcome is not None]
    return {
        "eligible": len(rows),
        "coverage": rate(len(scored), len(rows)),
        "reference_within_180_days": rate(len(verified), len(scored)),
        "unscored_reasons": dict(Counter(r.unscored_reason for r in rows if not r.scored)),
        "open_among_observed": rate(sum(opened), len(opened)),
        "open_missing": len(scored) - len(opened),
        "alerts_per_100_scored": 100 * len(alerts) / len(scored) if scored else None,
        "acknowledged_within_four_hours_among_observed": rate(sum(x <= 4 for x in ack), len(ack)),
        "acknowledgement_missing": len(alerts) - len(ack),
        "latency_seconds": distribution([r.latency for r in scored if r.latency is not None]),
        "review_hours_after_score": distribution(
            [r.review_hours for r in alerts if r.review_hours is not None]
        ),
        "decision_days": distribution([r.decision_days for r in scored if r.decision_days is not None]),
        "observed_route_concordance": rate(
            sum(historical_route(r, rule) == r.observed_route for r in concordant), len(concordant)
        ),
        "bands_verified": [asdict(b) for b in band_counts(outcomes, scores, rule)] if verified else [],
        "auc_verified": auc(outcomes, scores) if len(set(outcomes)) == 2 else None,
    }


def failure_modes(rows: Sequence[Encounter], rule: Boundaries) -> dict[str, Any]:
    verified = [r for r in rows if r.verified]
    errors: dict[str, list[Encounter]] = defaultdict(list)
    for row in verified:
        band = historical_route(row, rule)
        if row.outcome == 1 and band != "expedited":
            errors["tumour_" + band].append(row)
        elif row.outcome == 0 and band == "expedited":
            errors["non_tumour_expedited"].append(row)
    result = {}
    for key in ("tumour_routine", "tumour_review", "non_tumour_expedited"):
        cases = errors[key]
        known = [r.repeat_procedure for r in cases if r.repeat_procedure is not None]
        result[key] = {
            "frequency": rate(len(cases), len(verified)),
            "repeat_procedures": rate(sum(known), len(known)),
            "harm_grades": dict(
                Counter(str(r.harm_grade) if r.harm_grade is not None else "unknown" for r in cases)
            ),
            "ascertainment": dict(Counter(r.ascertainment or "unknown" for r in cases)),
        }
    return result


@dataclass(frozen=True)
class ReviewPoint:
    day: int
    scored_to_date: int
    recent_scored: int
    review_verified: int
    review_prevalence: float | None
    review_drift: bool | None
    routine_current: float | None
    routine_previous: float | None
    routine_trigger: bool | None


def available_at(row: Encounter, day: int) -> bool:
    return row.verified and row.pathology_day is not None and row.pathology_day <= day


def prevalence_in(
    rows: Sequence[Encounter], day: int, route: str, rule: Boundaries
) -> tuple[int, float | None]:
    cases = [r for r in rows if available_at(r, day) and historical_route(r, rule) == route]
    events = sum(r.outcome == 1 for r in cases)
    return len(cases), events / len(cases) if cases else None


def surveillance(
    rows: Sequence[Encounter],
    rule: Boundaries,
    reference_review: float,
    end_day: int,
    cadence: int = 14,
    review_window: int = 200,
    routine_window: int = 100,
) -> list[ReviewPoint]:
    if not 0 <= reference_review <= 1 or min(cadence, review_window, routine_window) <= 0:
        raise ValueError("Invalid monitoring profile")
    scored = sorted((r for r in rows if r.scored), key=lambda r: (r.day, r.encounter))
    if end_day < 0:
        raise ValueError("Monitoring horizon must be nonnegative")
    points = []
    for day in range(cadence - 1, end_day + 1, cadence):
        known = [r for r in scored if r.day <= day]
        recent = known[-review_window:]
        n_review, review = prevalence_in(recent, day, "review", rule)
        drift = None
        if len(recent) == review_window and review is not None:
            drift = abs(review - reference_review) > 0.08 + 1e-12
        last = known[-routine_window:]
        previous = known[-2 * routine_window : -routine_window]
        _, rate_a = prevalence_in(last, day, "routine", rule)
        _, rate_b = prevalence_in(previous, day, "routine", rule)
        trigger = None
        if len(previous) == routine_window and rate_a is not None and rate_b is not None:
            trigger = min(rate_a, rate_b) > 0.03
        points.append(
            ReviewPoint(day, len(known), len(recent), n_review, review, drift, rate_a, rate_b, trigger)
        )
    return points


def period_bands(rows: Sequence[Encounter], rule: Boundaries, stops: Sequence[int]) -> list[dict[str, Any]]:
    if not stops or sorted(set(stops)) != list(stops) or stops[0] < 0:
        raise ValueError("Period ends must be strictly increasing relative days")
    periods = []
    lower = -1
    for upper in stops:
        cases = [r for r in rows if lower < r.day <= upper and r.verified]
        bands = (
            band_counts(
                [r.outcome for r in cases if r.outcome is not None],
                [r.probability for r in cases if r.probability is not None],
                rule,
            )
            if cases
            else ()
        )
        periods.append(
            {
                "first_day": lower + 1,
                "last_day": upper,
                "verified": len(cases),
                "bands": [asdict(b) for b in bands],
            }
        )
        lower = upper
    return periods


def window_report(
    rows: Sequence[Encounter], rule: Boundaries, reference: float | None, end_day: int, stops: Sequence[int]
) -> dict[str, Any]:
    sites = sorted({r.site for r in rows})
    result = {
        "pooled": operational(rows, rule),
        "sites": {s: operational([r for r in rows if r.site == s], rule) for s in sites},
        "failure_modes": failure_modes(rows, rule),
        "periods": period_bands(rows, rule, stops),
    }
    if reference is not None:
        result["monitoring"] = [asdict(p) for p in surveillance(rows, rule, reference, end_day)]
    return result
