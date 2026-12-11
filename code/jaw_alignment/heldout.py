from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import rotate
from torch import Tensor

from .acquisition import LesionStudy, Observation
from .calibration import (
    Boundaries,
    Temperature,
    fit_temperature,
    pool_reliability,
    reliability,
    rule_constraints,
)
from .cohort_audit import grouped_discrimination
from .discrimination import auc
from .local_fit import Participant, data_batches
from .rounds import Federation, RoundArchive
from .scorebook import Score, operating_report
from .series import Lesion, load_lesions, taxonomy
from .settings import Imaging


class AcquisitionStudy(LesionStudy):
    def __init__(self, records: Sequence[Lesion], settings: Imaging, perturbation: str, seed: int) -> None:
        if perturbation not in {"original", "noise", "coarse_grid", "rotation"}:
            raise ValueError("Unknown acquisition perturbation")
        if perturbation == "coarse_grid":
            if settings.edge % 2:
                raise ValueError("Coarse-grid stress test needs an even crop edge")
            settings = replace(settings, spacing=settings.spacing * 2, edge=settings.edge // 2)
        super().__init__(records, settings, None)
        self.perturbation = perturbation
        self.seed = seed

    def __getitem__(self, index: int) -> Observation:
        observation = super().__getitem__(index)
        volume = observation.volume
        if self.perturbation == "noise":
            key = f"{self.seed}|{self.records[index].lesion}".encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
            noise = torch.randn(volume.shape, generator=torch.Generator().manual_seed(seed))
            volume = volume + 0.05 * noise
        elif self.perturbation == "coarse_grid":
            volume = torch.nn.functional.interpolate(
                volume[None], scale_factor=2, mode="trilinear", align_corners=False
            )[0]
        elif self.perturbation == "rotation":
            array = rotate(
                volume.numpy(), 30, axes=(-2, -1), reshape=False, order=1, mode="nearest", prefilter=False
            )
            volume = torch.from_numpy(array)
        return replace(observation, volume=volume)


@dataclass(frozen=True)
class Graded:
    probabilities: list[float]
    subtype_probabilities: list[list[float]]
    labels: list[int]
    subtypes: list[int]


@torch.no_grad()
def grade(client: Participant, dataset: AcquisitionStudy, temperature: Temperature) -> Graded:
    if not len(dataset):
        raise ValueError("No verified lesions in requested cohort")
    logits: list[Tensor] = []
    subtypes: list[Tensor] = []
    binary_truth: list[int] = []
    histology: list[int] = []
    client.model.eval()
    for batch in data_batches(dataset, client.settings.train.batch, False, 0, client.device):
        output = client.model(batch, paired=False)
        logits.append(output.tumour_logit.cpu())
        subtypes.append(torch.softmax(output.subtype_logits.float(), dim=1).cpu())
        binary_truth.extend(map(int, batch.tumour.tolist()))
        histology.extend(batch.subtype.tolist())
    calibrated = temperature.transform(torch.cat(logits).numpy())
    return Graded(calibrated.tolist(), torch.cat(subtypes).tolist(), binary_truth, histology)


def calibration_folds(federation: Federation) -> tuple[dict[str, Temperature], dict[str, Any]]:
    results = {}
    histograms = []
    for site, client in federation.clients.items():
        if not client.best_weights:
            raise ValueError("Local held-out selection is unavailable")
        client.model.load_state_dict(client.best_weights)
        logits, labels = client.validation_outputs()
        temperature = fit_temperature(labels.numpy(), logits.numpy())
        results[site] = temperature
        probabilities = temperature.transform(logits.numpy())
        histograms.append(reliability(labels.numpy(), probabilities, bins=20))
    pooled = pool_reliability(histograms)
    return results, {
        "development": rule_constraints(pooled, Boundaries().lower),
        "pooled_bins": [asdict(v) for v in pooled],
        "local_temperature": {k: asdict(v) for k, v in results.items()},
    }


def external_validation(
    federation: Federation,
    archive: RoundArchive,
    source: str,
    target: Sequence[str],
    variant: str,
    perturbation: str,
    replicates: int,
    evaluation_manifest: Path | None = None,
) -> dict[str, Any]:
    if not target or len(set(target)) != len(target) or not set(target).issubset({"F", "G", "H"}):
        raise ValueError("Choose a wholly reserved evaluation cohort")
    if "F" in target and len(target) != 1:
        raise ValueError("Evaluate the retrospective held-out site separately from the external cohort")
    federation.resume(archive)
    if source not in federation.clients:
        raise ValueError("Select an explicitly named development model")
    temperatures, development = calibration_folds(federation)
    client = federation.clients[source]
    with federation.inputs.dictionary.open(encoding="utf-8") as stream:
        dictionary = taxonomy(stream, federation.settings.loss.classes)
    records = load_lesions(
        evaluation_manifest or federation.inputs.manifest, dictionary, target, read_reports=False
    )
    if {r.site for r in records} != set(target):
        raise ValueError("A requested evaluation site has no lesions")
    development_records = [
        r
        for participant in federation.clients.values()
        for subset in (participant.train_data, participant.validation)
        for r in subset.records
    ]
    if (
        {r.patient for r in records} & {r.patient for r in development_records}
        or {r.lesion for r in records} & {r.lesion for r in development_records}
        or {r.series for r in records} & {r.series for r in development_records}
    ):
        raise ValueError("Reserved and development collections overlap")
    dataset = AcquisitionStudy(
        records, federation.settings.image, perturbation, federation.settings.train.seed
    )
    teacher, projection, adversary = (
        client.model.report,
        client.model.report_projection,
        client.model.institution,
    )
    try:
        client.model.report = None
        client.model.report_projection = None
        client.model.institution = None
        measured = grade(client, dataset, temperatures[source])
    finally:
        client.model.report, client.model.report_projection, client.model.institution = (
            teacher,
            projection,
            adversary,
        )
    rows = [
        Score(r.lesion, r.site, r.tumour, p, variant, "", None, "", r.scanner, "", "", r.acquisition_month)
        for r, p in zip(records, measured.probabilities, strict=True)
    ]
    posterior = np.asarray(measured.subtype_probabilities)
    subtype_areas = {}
    known = np.asarray(measured.subtypes) >= 0
    for diagnosis in dictionary:
        y = [int(t == diagnosis.ordinal) for t in measured.subtypes if t >= 0]
        subtype_areas[diagnosis.category] = (
            auc(y, posterior[known, diagnosis.ordinal]) if len(set(y)) == 2 else None
        )
    return {
        "source_model": source,
        "test_sites": list(target),
        "variant": variant,
        "acquisition": perturbation,
        "development_fit": development,
        "aggregate": operating_report(rows, Boundaries(), replicates, federation.settings.train.seed),
        "cohort": "retrospective_held_out" if set(target) == {"F"} else "external",
        "subtype_labelled": int(known.sum()),
        "subtype_areas": subtype_areas,
        "table5_groups": grouped_discrimination(records, dictionary, posterior),
    }
