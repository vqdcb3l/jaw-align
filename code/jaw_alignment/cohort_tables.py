from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .scorebook import binary_field, bounded_float, table_rows, unique_keys
from .series import code_value
from .silent_window import distribution, rate


@dataclass(frozen=True)
class Screening:
    lesion: str
    site: str
    preoperative_study: bool
    clinical_note: bool
    histopathology: bool
    odontogenic: bool
    recurrent: bool
    primary_available: bool
    treated_locally: bool

    def exclusion(self) -> str | None:
        if not self.preoperative_study:
            return "missing_preoperative_study"
        if not self.histopathology:
            return "no_histopathological_reference"
        if not self.treated_locally or not self.primary_available:
            return (
                "recurrent_without_primary"
                if self.recurrent and not self.primary_available
                else "outside_primary_service"
            )
        if not self.clinical_note:
            return "missing_clinical_note"
        if not self.odontogenic:
            return "outside_diagnostic_groups"
        return None


def screening_flow(path: Path) -> dict[str, Any]:
    indicators = (
        "preoperative_study",
        "clinical_note",
        "histopathology",
        "odontogenic",
        "recurrent",
        "primary_available",
        "treated_locally",
    )
    fields = {"lesion", "site", *indicators}
    rows = table_rows(path, fields)
    unique_keys((r["lesion"],) for r in rows)
    sites: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        observation = Screening(
            code_value(row["lesion"]),
            code_value(row["site"]),
            *(bool(binary_field(row[k])) for k in indicators),
        )
        sites[observation.site][observation.exclusion() or "included"] += 1
    total: Counter[str] = Counter()
    for counts in sites.values():
        total.update(counts)
    return {"screened": len(rows), "flow": dict(total), "by_site": {k: dict(v) for k, v in sites.items()}}


FEATURES = (
    "female",
    "symptomatic",
    "swelling",
    "pain",
    "paraesthesia",
    "posterior_mandible",
    "anterior_maxilla",
    "multilocular",
    "perforation",
    "resorption",
    "impacted_tooth",
    "displacement",
    "comorbidity",
    "public_insurance",
    "recurrence",
    "second_procedure",
)
TREATMENTS = {"enucleation_curettage", "resection", "marsupialisation", "biopsy_only"}


@dataclass(frozen=True)
class Baseline:
    lesion: str
    patient: str
    site: str
    tumour: int
    age: float | None
    diameter: float | None
    followup: float | None
    treatment: str
    features: dict[str, int | None]


def read_baseline(path: Path) -> list[Baseline]:
    core = {"lesion", "patient", "site", "tumour"}
    optional = {"age", "diameter", "followup", "treatment", *FEATURES}
    data = table_rows(path, core, optional)
    unique_keys((r["lesion"],) for r in data)
    result = []
    for row in data:

        def numeric(name: str) -> float | None:
            text = row.get(name, "")
            return bounded_float(text, 0, math.inf) if text else None

        treatment = row.get("treatment", "")
        if treatment and treatment not in TREATMENTS:
            raise ValueError("Invalid first-treatment group")
        features = {key: binary_field(row[key]) if row.get(key) else None for key in FEATURES}
        result.append(
            Baseline(
                code_value(row["lesion"]),
                code_value(row["patient"]),
                code_value(row["site"]),
                binary_field(row["tumour"]),
                numeric("age"),
                numeric("diameter"),
                numeric("followup"),
                treatment,
                features,
            )
        )
    return result


def sample_summary(values: Sequence[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "mean": float(np.mean(values)) if values else None,
        "sample_sd": float(np.std(values, ddof=1)) if len(values) >= 2 else None,
        "quantiles": distribution(values),
    }


def baseline_statistics(rows: Sequence[Baseline]) -> dict[str, Any]:
    def by_feature(key: str) -> dict[str, Any]:
        known = [r.features[key] for r in rows if r.features[key] is not None]
        return {"measured": rate(sum(x == 1 for x in known), len(known)), "missing": len(rows) - len(known)}

    treatments = Counter(r.treatment for r in rows if r.treatment)
    treatment_total = sum(treatments.values())
    conservative = [
        r for r in rows if r.tumour == 1 and r.treatment in {"marsupialisation", "enucleation_curettage"}
    ]
    subsequent = [
        r.features["second_procedure"] for r in conservative if r.features["second_procedure"] is not None
    ]
    return {
        "lesions": len(rows),
        "patients": len({r.patient for r in rows}),
        "tumours": sum(r.tumour for r in rows),
        "age": sample_summary([r.age for r in rows if r.age is not None]),
        "maximum_diameter": sample_summary([r.diameter for r in rows if r.diameter is not None]),
        "followup_months": sample_summary([r.followup for r in rows if r.followup is not None]),
        "features": {k: by_feature(k) for k in FEATURES},
        "treatment": {k: rate(treatments[k], treatment_total) for k in sorted(TREATMENTS)},
        "treatment_missing": len(rows) - treatment_total,
        "conservative_first_tumours": len(conservative),
        "second_procedures_after_conservative": rate(sum(v == 1 for v in subsequent), len(subsequent)),
    }


def baseline_report(rows: Sequence[Baseline]) -> dict[str, Any]:
    def grouped(selector: Callable[[Baseline], str]) -> dict[str, Any]:
        groups: dict[str, list[Baseline]] = defaultdict(list)
        for row in rows:
            groups[selector(row)].append(row)
        return {k: baseline_statistics(v) for k, v in sorted(groups.items())}

    locations: dict[str, str] = {}
    for row in rows:
        if locations.setdefault(row.patient, row.site) != row.site:
            raise ValueError("Patient crosses site boundary in clinical table")
    return {
        "cohort": baseline_statistics(rows),
        "institutions": grouped(lambda r: r.site),
        "diagnosis": grouped(lambda r: "tumour" if r.tumour else "cyst"),
    }
