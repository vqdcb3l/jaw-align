from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from .discrimination import auc
from .published import published_cohorts
from .reader_panel import Panel, read_panel
from .series import Diagnosis, Lesion, RegistryEntry, registry_rows, taxonomy
from .silent_window import read_window


def grouped_discrimination(
    records: Sequence[Lesion], diagnoses: Sequence[Diagnosis], probabilities: np.ndarray[Any, Any]
) -> dict[str, Any]:
    known = [i for i, row in enumerate(records) if row.table5_group]
    expected_groups = published_cohorts()["table5"]
    if set(d.table5_group for d in diagnoses) != set(expected_groups):
        return {"labelled": len(known), "unlabelled": len(records) - len(known), "groups": None}
    result = {}
    for name in expected_groups:
        columns = [d.ordinal for d in diagnoses if d.table5_group == name]
        y = [int(records[i].table5_group == name) for i in known]
        scores = probabilities[np.ix_(known, columns)].sum(axis=1)
        result[name] = {"positive": sum(y), "one_vs_rest": auc(y, scores) if len(set(y)) == 2 else None}
    return {"labelled": len(known), "unlabelled": len(records) - len(known), "groups": result}


def study_sites(dataset: str, sites: Sequence[str] | None) -> tuple[str, ...]:
    registered = published_cohorts()["sites"]
    valid = tuple(s for s, record in registered.items() if dataset in {record["role"], record["cohort"]})
    selected = tuple(sites) if sites is not None else valid
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(valid):
        raise ValueError("Sites do not belong to the selected study cohort")
    return selected


def reconcile(expected: dict[str, int], observed: dict[str, int], missing_input: bool) -> dict[str, Any]:
    if missing_input:
        return {"published": expected, "observed": None, "discrepancies": None}
    discrepancies = {
        name: {"observed": observed.get(name), "published": count}
        for name, count in expected.items()
        if observed.get(name) != count
    }
    return {
        "published": expected,
        "observed": observed,
        "discrepancies": discrepancies,
    }


def cohort_audit(
    dataset: str, path: Path | None, dictionary: Path | None, sites: Sequence[str] | None, classes: int
) -> dict[str, Any]:
    source = published_cohorts()
    expected: dict[str, int] = {}
    observed: dict[str, int] = {}
    coverage: dict[str, Any] = {}
    if dataset == "silent_window":
        if sites is not None:
            raise ValueError("Silent-window totals cover all four participating sites")
        window = source["silent_window"]
        expected.update({key: window[key] for key in ("eligible", "scored", "verified", "tumours_verified")})
        for site, (n, tumours) in window["site_verified"].items():
            expected[f"{site}.verified"] = n
            expected[f"{site}.tumours_verified"] = tumours
        if path is not None:
            encounters = read_window(path)
            if not {r.site for r in encounters} <= set(window["site_verified"]):
                raise ValueError("Unregistered site in the 2025 silent window")
            last_day = (date.fromisoformat(window["end"]) - date.fromisoformat(window["start"])).days
            if any(r.day > last_day for r in encounters):
                raise ValueError("Accrual day outside the prospective silent window")
            verified = [r for r in encounters if r.verified]
            observed.update(
                eligible=len(encounters),
                scored=sum(r.scored for r in encounters),
                verified=len(verified),
                tumours_verified=sum(r.outcome == 1 for r in verified),
            )
            for site in window["site_verified"]:
                local = [r for r in verified if r.site == site]
                observed[f"{site}.verified"] = len(local)
                observed[f"{site}.tumours_verified"] = sum(r.outcome == 1 for r in local)
    elif dataset == "reader_panel":
        if sites is not None:
            raise ValueError("The reader panel has its own case denominator")
        panel = source["reader_panel"]
        expected.update({key: panel[key] for key in ("cases", "tumours", "readers")})
        expected.update({f"specialty.{k}": n for k, n in panel["reader_specialties"].items()})
        if path is not None:
            reads = Panel(read_panel(path), washout=panel["washout_days"])
            specialties = Counter(reads.specialty.values())
            observed.update({f"specialty.{k}": specialties[k] for k in panel["reader_specialties"]})
            coverage["unmapped_reader_specialties"] = sum(
                n for k, n in specialties.items() if k not in panel["reader_specialties"]
            )
            observed.update(
                cases=len(reads.truth),
                tumours=sum(y for y, _ in reads.truth.values()),
                readers=len(reads.readers),
            )
    else:
        chosen = study_sites(dataset, sites)
        for site in chosen:
            record = source["sites"][site]
            for key in ("patients", "lesions", "cysts", "tumours"):
                if record[key] is not None:
                    expected[f"{site}.{key}"] = record[key]
        for field in ("patients", "lesions", "cysts", "tumours"):
            if all(f"{s}.{field}" in expected for s in chosen):
                expected["total." + field] = sum(expected[f"{s}.{field}"] for s in chosen)
        if path is not None:
            if dictionary is not None:
                with dictionary.open(encoding="utf-8") as stream:
                    coding = taxonomy(stream, classes)
            else:
                coding = ()
            records = [RegistryEntry.parse(row, coding) for row in registry_rows(path, chosen, imaging=False)]
            for s in chosen:
                site_lesions = [r for r in records if r.site == s]
                positives = sum(r.tumour for r in site_lesions)
                observed[f"{s}.patients"] = len({r.patient for r in site_lesions})
                observed[f"{s}.lesions"] = len(site_lesions)
                observed[f"{s}.tumours"] = positives
                observed[f"{s}.cysts"] = len(site_lesions) - positives
                expected[f"{s}.unlisted_scanner"] = 0
                observed[f"{s}.unlisted_scanner"] = sum(
                    bool(r.scanner) and r.scanner not in source["sites"][s]["scanners"] for r in site_lesions
                )
            for field in ("patients", "lesions", "cysts", "tumours"):
                observed["total." + field] = sum(observed[f"{s}.{field}"] for s in chosen)
            coverage["scanner_recorded"] = sum(bool(r.scanner) for r in records)
            coverage["acquisition_month_recorded"] = sum(bool(r.acquisition_month) for r in records)
            if set(chosen) == set("ABCDEF"):
                groups = Counter(r.table5_group for r in records)
                coverage["table5_group_recorded"] = len(records) - groups[""]
                if records and "" not in groups:
                    for group, values in source["table5"].items():
                        expected["table5." + group] = values["lesions"]
                        observed["table5." + group] = groups[group]
    return {
        "dataset": dataset,
        "comparison": reconcile(expected, observed, path is None),
        "metadata_coverage": coverage,
    }
