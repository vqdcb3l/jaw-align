from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .calibration import Boundaries
from .scorebook import binary_field, bounded_float, table_rows, unique_keys
from .series import code_value
from .silent_window import rate

DOMAINS = (
    "image_feed",
    "identity_linkage",
    "clinical_owner",
    "review_capacity",
    "reader_training",
    "governance",
    "staffing",
    "equity_monitoring",
)


@dataclass(frozen=True)
class Capability:
    site: str
    domain: str
    state: str

    @classmethod
    def parse(cls, row: dict[str, str]) -> Capability:
        domain, state = row["domain"], row["state"]
        if domain not in DOMAINS:
            raise ValueError("Unrecognised service prerequisite")
        if state not in {"met", "partial", "absent", "unknown"}:
            raise ValueError("Unrecognised assessment state")
        return cls(code_value(row["site"]), domain, state)


def service_readiness(path: Path) -> dict[str, Any]:
    records = [Capability.parse(r) for r in table_rows(path, {"site", "domain", "state"})]
    unique_keys((r.site, r.domain) for r in records)
    sites = sorted({r.site for r in records})
    matrix = {(r.site, r.domain): r.state for r in records}
    result = {}
    for domain in DOMAINS:
        values = [matrix.get((s, domain), "unknown") for s in sites]
        counted = Counter(values)
        if counted["unknown"] == len(sites):
            assessment = "unknown"
        elif counted["absent"] == len(sites):
            assessment = "absent"
        elif counted["met"] == len(sites):
            assessment = "fully_met"
        else:
            assessment = "incomplete"
        result[domain] = {
            "assessment": assessment,
            "met_sites": counted["met"],
            "partial_sites": counted["partial"],
            "absent_sites": counted["absent"],
            "unknown_sites": counted["unknown"],
        }
    return {
        "sites": sites,
        "fully_met_prerequisites": sum(r["assessment"] == "fully_met" for r in result.values()),
        "prerequisites": result,
    }


@dataclass(frozen=True)
class AdjudicatedCase:
    key: str
    subtype: str
    morphology: str
    diameter: float
    probability: float
    outcome: int
    model_appropriate: bool
    management_appropriate: bool
    subsequent_operation: bool | None

    @classmethod
    def parse(cls, row: dict[str, str]) -> AdjudicatedCase:
        repeat = (
            None if row["subsequent_operation"] == "" else bool(binary_field(row["subsequent_operation"]))
        )
        return cls(
            code_value(row["case"]),
            code_value(row["subtype"]),
            code_value(row["morphology"]),
            bounded_float(row["diameter"], 0, float("inf")),
            bounded_float(row["probability"], 0, 1),
            binary_field(row["outcome"]),
            bool(binary_field(row["model_appropriate"])),
            bool(binary_field(row["management_appropriate"])),
            repeat,
        )


def case_review(cases: Sequence[AdjudicatedCase]) -> dict[str, Any]:
    if not cases:
        raise ValueError("No expert-adjudicated cases")
    unique_keys((case.key,) for case in cases)
    route = Boundaries().labels([case.probability for case in cases])
    adjudication: Counter[str] = Counter()
    strata: dict[str, Counter[str]] = defaultdict(Counter)
    by_route: dict[str, list[AdjudicatedCase]] = defaultdict(list)
    for case, index in zip(cases, route, strict=True):
        band = ("routine", "review", "expedited")[index]
        by_route[band].append(case)
        if case.model_appropriate:
            status = "both_appropriate" if case.management_appropriate else "model_only"
        else:
            status = "management_only" if case.management_appropriate else "neither_appropriate"
        adjudication[status] += 1
        strata[case.subtype][status] += 1
    routine_misses = [r for r in by_route["routine"] if r.outcome == 1]
    repeat = [r.subsequent_operation for r in routine_misses if r.subsequent_operation is not None]
    return {
        "adjudicated": len(cases),
        "appropriateness": dict(adjudication),
        "subtype": {s: dict(c) for s, c in strata.items()},
        "routes": {s: len(v) for s, v in by_route.items()},
        "routine_tumours": len(routine_misses),
        "small_unilocular_routine_tumours": sum(
            r.diameter <= 10 and r.morphology == "unilocular" for r in routine_misses
        ),
        "subsequent_operations_in_verified_routine_misses": rate(sum(repeat), len(repeat)),
    }


def adjudication_report(path: Path) -> dict[str, Any]:
    fields = {
        "case",
        "subtype",
        "morphology",
        "diameter",
        "probability",
        "outcome",
        "model_appropriate",
        "management_appropriate",
        "subsequent_operation",
    }
    return case_review([AdjudicatedCase.parse(r) for r in table_rows(path, fields)])
