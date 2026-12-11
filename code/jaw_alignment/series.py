from __future__ import annotations

import csv
import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
from numpy.typing import NDArray

from .published import disease_group, published_cohorts


def local_file(root: Path, name: str) -> Path:
    item = Path(name)
    if not name or item.is_absolute() or ".." in item.parts:
        raise ValueError("A series or report needs a collection-relative name")
    resolved = (root / item).resolve()
    if not resolved.is_relative_to(root.resolve()) or not resolved.is_file():
        raise ValueError("Collection member unavailable")
    return resolved


def parse_triplet(raw: str, positive: bool = False) -> tuple[float, float, float]:
    values = [float(v) for v in raw.split(",")]
    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        raise ValueError("Expected three finite coordinates in depth, row, column order")
    if positive and min(values) <= 0:
        raise ValueError("Voxel spacing must be positive")
    return values[0], values[1], values[2]


def code_value(value: str) -> str:
    if not re.fullmatch("[A-Za-z0-9_-]{1,64}", value):
        raise ValueError("Study keys must be opaque codes")
    return value


@dataclass(frozen=True)
class Diagnosis:
    ordinal: int
    group: int
    category: str
    table5_group: str = ""


def taxonomy(source: TextIO, classes: int) -> tuple[Diagnosis, ...]:
    rows = csv.DictReader(source)
    fields = set(rows.fieldnames or [])
    if fields not in (
        {"class", "tumour", "category"},
        {"class", "tumour", "category", "table5_group"},
    ) or len(fields) != len(rows.fieldnames or []):
        raise ValueError("Expected class, tumour and category in the coding dictionary")
    records = sorted(
        (
            Diagnosis(
                int(row["class"]),
                int(row["tumour"]),
                code_value(row["category"]),
                row.get("table5_group", ""),
            )
            for row in rows
        ),
        key=lambda entry: entry.ordinal,
    )
    if [r.ordinal for r in records] != list(range(classes)):
        raise ValueError("Supply one diagnosis for every class, starting at zero")
    if {r.group for r in records} != {0, 1}:
        raise ValueError("Diagnosis mapping must include both cysts and tumours")
    if len({r.category for r in records}) != classes:
        raise ValueError("Duplicate histological code")
    if "table5_group" in fields:
        for item in records:
            if disease_group(item.table5_group) != item.group:
                raise ValueError("Table 5 grouping disagrees with the binary diagnosis")
    return tuple(records)


def geometry(
    row: dict[str, str], modality: str
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    spacing = row["spacing"]
    centre = row.get("centre", "")
    box = row.get("bbox", "")
    if bool(centre) == bool(box):
        raise ValueError("Supply exactly one lesion centre or bounding box")
    if modality == "panoramic" and len(spacing.split(",")) == 2:
        spacing = "1," + spacing
    if box:
        limits = [float(v) for v in box.split(",")]
        dimensions = 2 if modality == "panoramic" else 3
        if len(limits) != 2 * dimensions or not all(math.isfinite(v) for v in limits):
            raise ValueError("Bounding box coordinates must match the imaging dimensions")
        lows, highs = limits[:dimensions], limits[dimensions:]
        if any(low < 0 or low > high for low, high in zip(lows, highs, strict=True)):
            raise ValueError("Invalid bounding box extents")
        centre = ",".join(str((low + high) / 2) for low, high in zip(lows, highs, strict=True))
    if modality == "panoramic" and len(centre.split(",")) == 2:
        centre = "0," + centre
    return parse_triplet(spacing, positive=True), parse_triplet(centre)


@dataclass(frozen=True)
class RegistryEntry:
    lesion: str
    patient: str
    site: str
    subtype: int
    tumour: int
    table5_group: str
    acquisition_month: str
    scanner: str

    @classmethod
    def parse(cls, row: dict[str, str], dictionary: Sequence[Diagnosis]) -> RegistryEntry:
        site = row["site"]
        if site not in tuple("ABCDEFGH"):
            raise ValueError("Unknown hospital code")
        source_site = published_cohorts()["sites"][site]
        if row.get("cohort") and row["cohort"] != source_site["cohort"]:
            raise ValueError("Cohort and site disagree with Tables 1 and 25")
        month = row.get("acquisition_month", "")
        if month and (
            not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month)
            or int(month[:4]) < source_site["start_year"]
            or month > source_site["last_month"]
        ):
            raise ValueError("Index imaging month is outside the site accrual period")
        raw_subtype = row.get("class", "")
        raw_binary = row.get("tumour", "")
        group = row.get("table5_group", "")
        if raw_binary and raw_binary not in {"0", "1"}:
            raise ValueError("Invalid histopathological binary outcome")
        if raw_subtype:
            subtype = int(raw_subtype)
            if not 0 <= subtype < len(dictionary):
                raise ValueError("Unmapped diagnosis")
            diagnosis = dictionary[subtype]
            tumour = diagnosis.group
            if group and diagnosis.table5_group and group != diagnosis.table5_group:
                raise ValueError("Recorded subtype group disagrees with the clinical crosswalk")
            group = group or diagnosis.table5_group
        else:
            if not raw_binary and not group:
                raise ValueError("Every lesion requires an observed histopathological outcome")
            subtype = -1
            tumour = int(raw_binary) if raw_binary else disease_group(group)
        if (group and disease_group(group) != tumour) or (raw_binary and int(raw_binary) != tumour):
            raise ValueError("Discordant histopathology labels")
        scanner = row.get("scanner", "")
        if scanner and scanner not in {"V1", "V2", "V3", "V4"}:
            raise ValueError("Unknown scanner family")
        return cls(
            code_value(row["lesion"]),
            code_value(row["patient"]),
            site,
            subtype,
            tumour,
            group,
            month,
            scanner,
        )


@dataclass(frozen=True)
class Lesion:
    lesion: str
    patient: str
    site: str
    modality: str
    series: Path
    report: Path | None
    spacing: tuple[float, float, float]
    centre: tuple[float, float, float]
    subtype: int
    tumour: int
    fold: str
    scanner: str = ""
    table5_group: str = ""
    acquisition_month: str = ""

    @classmethod
    def parse(
        cls, row: dict[str, str], root: Path, dictionary: Sequence[Diagnosis], read_reports: bool = True
    ) -> Lesion:
        modality = row["modality"]
        if modality not in {"cbct", "panoramic"}:
            raise ValueError("Unrecognised imaging acquisition")
        registry = RegistryEntry.parse(row, dictionary)
        site = registry.site
        if (
            row.get("cohort")
            and registry.scanner
            and registry.scanner not in published_cohorts()["sites"][site]["scanners"]
        ):
            raise ValueError("Scanner family is outside the stated cohort site profile")
        spacing, centre = geometry(row, modality)
        fold = row["fold"]
        if site in "ABCDE" and fold not in {"", "train", "validation"}:
            raise ValueError("Invalid development fold")
        if site in "FGH" and fold not in {"", "test"}:
            raise ValueError("Reserved hospitals can only be evaluated")
        return cls(
            registry.lesion,
            registry.patient,
            site,
            modality,
            local_file(root, row["series"]),
            (
                local_file(root, row["report"])
                if read_reports and site in "ABCDE" and row.get("report")
                else None
            ),
            spacing,
            centre,
            registry.subtype,
            registry.tumour,
            fold,
            registry.scanner,
            registry.table5_group,
            registry.acquisition_month,
        )


@dataclass(frozen=True)
class Partition:
    train: tuple[Lesion, ...]
    validation: tuple[Lesion, ...]


def registry_rows(manifest: Path, sites: Sequence[str] | None, imaging: bool) -> Iterator[dict[str, str]]:
    required = {"lesion", "patient", "site"}
    imaging_fields = {"modality", "series", "spacing", "fold"}
    if imaging:
        required |= imaging_fields
    with manifest.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        optional = {
            "class",
            "tumour",
            "table5_group",
            "report",
            "centre",
            "bbox",
            "scanner",
            "cohort",
            "acquisition_month",
        }
        if (
            not required <= fields
            or not fields <= required | optional | imaging_fields
            or (imaging and not fields & {"centre", "bbox"})
            or not fields & {"class", "tumour", "table5_group"}
            or len(fields) != len(reader.fieldnames or [])
        ):
            raise ValueError("Series manifest does not match the lesion schema")
        all_patients: dict[str, str] = {}
        all_lesions: set[str] = set()
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Malformed lesion row")
            site = row["site"]
            if site not in published_cohorts()["sites"]:
                raise ValueError("Unknown hospital code")
            lesion, patient = code_value(row["lesion"]), code_value(row["patient"])
            if lesion in all_lesions:
                raise ValueError("Duplicate lesion")
            all_lesions.add(lesion)
            if all_patients.setdefault(patient, site) != site:
                raise ValueError("A patient crosses hospital boundaries")
            if sites is None or site in sites:
                yield row


def load_lesions(
    manifest: Path,
    dictionary: Sequence[Diagnosis],
    sites: Sequence[str] | None = None,
    read_reports: bool = True,
) -> tuple[Lesion, ...]:
    records = tuple(
        Lesion.parse(row, manifest.parent, dictionary, read_reports)
        for row in registry_rows(manifest, sites, imaging=True)
    )
    seen_series: dict[Path, tuple[str, str]] = {}
    for item in records:
        if seen_series.setdefault(item.series, (item.patient, item.site)) != (item.patient, item.site):
            raise ValueError("A series crosses patient boundaries")
    if not records:
        raise ValueError("Empty collection")
    return records


def partition(records: Iterable[Lesion], site: str, fraction: float, seed: int) -> Partition:
    if site not in tuple("ABCDE"):
        raise ValueError("Attempted to train on a reserved site")
    local = [r for r in records if r.site == site]
    groups: dict[str, list[Lesion]] = defaultdict(list)
    for item in local:
        groups[item.patient].append(item)
    if len(groups) < 2:
        raise ValueError("Local validation requires distinct patients")
    fixed = any(row.fold for row in local)
    if fixed and any(not row.fold for row in local):
        raise ValueError("Explicit and unspecified folds occur at the same site")
    if fixed:
        for rows in groups.values():
            if len({r.fold for r in rows}) != 1:
                raise ValueError("Lesions from one patient cross training folds")
        held = {key for key, rows in groups.items() if rows[0].fold == "validation"}
    else:

        def patient_rank(key: str) -> bytes:
            return hashlib.sha256(f"{seed}|{site}|{key}".encode()).digest()

        ordered = sorted(groups, key=patient_rank)
        n = min(len(ordered) - 1, max(1, round(len(ordered) * fraction)))
        held = set(ordered[:n])
    training = tuple(r for r in local if r.patient not in held)
    validation = tuple(r for r in local if r.patient in held)
    if not training or not validation:
        raise ValueError("Each local fold must be nonempty")
    if any(r.subtype < 0 for r in training):
        raise ValueError("Local optimisation requires mapped fine classes in the training fold")
    return Partition(training, validation)


def eligible_scanners(records: Sequence[Lesion], excluded: str) -> tuple[Lesion, ...]:
    if excluded == "none":
        return tuple(records)
    if any(not r.scanner for r in records if r.site in "ABCDE"):
        raise ValueError("Withholding a scanner requires acquisition metadata for all development lesions")
    if not any(r.scanner == excluded and r.site in "ABCDE" for r in records):
        raise ValueError("Withheld family has no development observations")
    return tuple(r for r in records if r.scanner != excluded or r.site not in "ABCDE")


def accrual(records: Sequence[Lesion]) -> dict[str, dict[str, int]]:
    result = {}
    for site in sorted({r.site for r in records}):
        local = [r for r in records if r.site == site]
        modalities = Counter(r.modality for r in local)
        tumours = sum(r.tumour for r in local)
        result[site] = {
            "patients": len({r.patient for r in local}),
            "lesions": len(local),
            "cysts": len(local) - tumours,
            "tumours": tumours,
            "cbct": modalities["cbct"],
            "panoramic": modalities["panoramic"],
        }
    return result


def numeric_series(item: Lesion) -> NDArray[np.float32]:
    volume = np.load(item.series, allow_pickle=False)
    rank = 3 if item.modality == "cbct" else 2
    if not isinstance(volume, np.ndarray) or volume.ndim != rank:
        raise ValueError("Array rank does not match acquisition modality")
    if volume.dtype.kind not in "ifu" or not volume.size:
        raise ValueError("Expected a nonempty scalar intensity field")
    result = np.asarray(volume, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Series contains nonfinite intensity")
    return result
