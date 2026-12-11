from __future__ import annotations

import copy
import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .acquisition import ClinicalVocabulary, LesionStudy, MiniBatch, batch_indices, collate
from .encoders import LocalModel
from .series import Lesion, Partition
from .settings import Settings
from .summaries import ClassMeans, EmbeddingSums, local_objective


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def data_batches(
    dataset: LesionStudy,
    batch: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
) -> Iterator[MiniBatch]:
    pad = dataset.vocabulary.pad if dataset.vocabulary is not None else 0
    for indices in batch_indices(len(dataset), batch, shuffle, seed):
        yield collate([dataset[index] for index in indices], pad).to(device)


@dataclass(frozen=True)
class LocalStats:
    observations: int
    updates: int
    mean_loss: float
    validation_bce: float


class Participant:
    def __init__(
        self,
        site: str,
        model: LocalModel,
        folds: Partition,
        vocabulary: ClinicalVocabulary | None,
        settings: Settings,
        device: torch.device,
    ) -> None:
        self.site = site
        self.settings = settings
        self.device = device
        self.model = model.to(device)
        self.train_data = LesionStudy(folds.train, settings.image, vocabulary)
        self.image_data = LesionStudy(folds.train, settings.image, None)
        self.validation = LesionStudy(folds.validation, settings.image, None)
        self.optimiser = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=settings.train.lr,
            weight_decay=settings.train.decay,
        )
        steps = math.ceil(math.ceil(len(self.train_data) / settings.train.batch) / settings.train.accumulate)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimiser, T_max=settings.train.rounds * settings.train.epochs * steps
        )
        self.updates = 0
        self.best_loss = math.inf
        self.stale = 0
        self.best_weights: dict[str, Tensor] = {}
        self.objective = settings.loss
        self.selected_weight: float | None = None

    @property
    def stopped(self) -> bool:
        return self.stale >= self.settings.train.patience

    def local_seed(self, round_number: int, epoch: int) -> int:
        return self.settings.train.seed + 100003 * round_number + 101 * epoch + sum(map(ord, self.site))

    def step_group(self, batches: Sequence[MiniBatch], shared: Tensor | None) -> float:
        size = sum(len(b.tumour) for b in batches)
        self.optimiser.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for batch in batches:
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.settings.train.precision == "bfloat16",
            ):
                encoded = self.model(batch)
                terms = local_objective(encoded, batch, self.objective, shared)
            if not torch.isfinite(terms.total):
                raise FloatingPointError("Nonfinite local objective")
            weight = len(batch.tumour)
            torch.autograd.backward(terms.total * (weight / size))
            loss_sum += float(terms.total.detach()) * weight
        for parameter in self.model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError("Nonfinite local gradient")
        self.optimiser.step()
        self.scheduler.step()
        self.updates += 1
        return loss_sum

    def select_summary_weight(self, number: int, reference: Tensor) -> None:
        if self.selected_weight is not None or self.objective.summary_weight == 0:
            return
        candidates = self.settings.loss.summary_candidates
        if len(candidates) == 1:
            self.selected_weight = candidates[0]
        else:
            initial = copy.deepcopy(self.state())
            observed = []
            for weight in candidates:
                self.restore(copy.deepcopy(initial))
                self.objective = replace(self.settings.loss, summary_weight=weight)
                self.train_round(number, reference)
                scores, outcomes = self.validation_outputs()
                loss = float(torch.nn.functional.binary_cross_entropy_with_logits(scores, outcomes))
                observed.append((loss, weight))
            self.restore(initial)
            self.selected_weight = min(observed)[1]
        self.objective = replace(self.settings.loss, summary_weight=self.selected_weight)

    def train_round(self, number: int, shared: Tensor | None) -> tuple[int, int, float]:
        plan = self.settings.train
        if number > plan.freeze_after:
            self.model.image.requires_grad_(False)
        self.model.train()
        total = 0.0
        observations = 0
        before = self.updates
        target = None if shared is None else shared.to(self.device)
        for epoch in range(plan.epochs):
            batches = data_batches(
                self.train_data, plan.batch, True, self.local_seed(number, epoch), self.device
            )
            group: list[MiniBatch] = []
            for batch in batches:
                group.append(batch)
                observations += len(batch.tumour)
                if len(group) == plan.accumulate:
                    total += self.step_group(group, target)
                    group.clear()
            if group:
                total += self.step_group(group, target)
        return observations, self.updates - before, total / observations

    @torch.no_grad()
    def validation_outputs(self) -> tuple[Tensor, Tensor]:
        self.model.eval()
        logits: list[Tensor] = []
        labels: list[Tensor] = []
        for batch in data_batches(self.validation, self.settings.train.batch, False, 0, self.device):
            output = self.model(batch, paired=False)
            logits.append(output.tumour_logit.float().cpu())
            labels.append(batch.tumour.cpu())
        return torch.cat(logits), torch.cat(labels)

    def assess(self) -> float:
        logits, labels = self.validation_outputs()
        loss = float(torch.nn.functional.binary_cross_entropy_with_logits(logits, labels))
        if loss < self.best_loss:
            self.best_loss = loss
            self.stale = 0
            self.best_weights = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        else:
            self.stale += 1
        return loss

    @torch.no_grad()
    def summaries(self) -> ClassMeans:
        self.model.eval()
        local = EmbeddingSums(self.settings.loss.classes, self.settings.loss.dimensions, self.device)
        for batch in data_batches(self.image_data, self.settings.train.batch, False, 0, self.device):
            local.add(self.model(batch, paired=False).image, batch.subtype)
        return local.means()

    def state(self) -> dict[str, Any]:
        return {
            "model": self.model.state_dict(),
            "optimiser": self.optimiser.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "updates": self.updates,
            "best_loss": self.best_loss,
            "stale": self.stale,
            "best_weights": self.best_weights,
            "selected_weight": self.selected_weight,
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state["model"])
        self.optimiser.load_state_dict(state["optimiser"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.updates = int(state["updates"])
        self.best_loss = float(state["best_loss"])
        self.stale = int(state["stale"])
        self.best_weights = state["best_weights"]
        self.selected_weight = state["selected_weight"]
        self.objective = (
            self.settings.loss
            if self.selected_weight is None
            else replace(self.settings.loss, summary_weight=self.selected_weight)
        )


def merge_partitions(folds: Sequence[Partition]) -> Partition:
    train: list[Lesion] = []
    validation: list[Lesion] = []
    for site in folds:
        train.extend(site.train)
        validation.extend(site.validation)
    return Partition(tuple(train), tuple(validation))
