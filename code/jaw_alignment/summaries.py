from __future__ import annotations

import math
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .acquisition import MiniBatch
from .encoders import Encoded
from .settings import Exchange, Objective


@dataclass(frozen=True)
class ClassMeans:
    vectors: Tensor
    counts: Tensor

    @property
    def present(self) -> Tensor:
        return self.counts > 0


class EmbeddingSums:
    def __init__(self, classes: int, width: int, device: torch.device) -> None:
        self.sums = torch.zeros(classes, width, device=device, dtype=torch.float64)
        self.counts = torch.zeros(classes, device=device, dtype=torch.int64)

    @torch.no_grad()
    def add(self, embedding: Tensor, labels: Tensor) -> None:
        if embedding.shape != (labels.numel(), self.sums.shape[1]):
            raise ValueError("Class update dimensions disagree")
        if not torch.isfinite(embedding).all():
            raise ValueError("Nonfinite embedding in local summary")
        self.sums.index_add_(0, labels, embedding.detach().to(self.sums))
        self.counts.index_add_(0, labels, torch.ones_like(labels))

    def means(self) -> ClassMeans:
        denominator = self.counts.clamp_min(1).to(self.sums).unsqueeze(1)
        return ClassMeans((self.sums / denominator).float(), self.counts.clone())


def consistency(image: Tensor, labels: Tensor, reference: Tensor) -> Tensor:
    classes = reference.size(0)
    sums = image.new_zeros(reference.shape).index_add(0, labels, image)
    counts = torch.bincount(labels, minlength=classes)
    present = counts > 0
    means = sums[present] / counts[present, None]
    target = reference[present].detach().to(means)
    return (means - target).square().sum(dim=1).mean()


@dataclass(frozen=True)
class LossTerms:
    total: Tensor
    diagnosis: Tensor
    subtype: Tensor
    paired: Tensor
    agreement: Tensor
    site: Tensor


def local_objective(
    output: Encoded, batch: MiniBatch, specification: Objective, reference: Tensor | None
) -> LossTerms:
    diagnosis = F.binary_cross_entropy_with_logits(output.tumour_logit.float(), batch.tumour)
    subtype = F.cross_entropy(output.subtype_logits.float(), batch.subtype)
    zero = diagnosis.new_zeros(())
    paired = zero
    site = zero
    agreement = zero
    if specification.paired_weight:
        if output.report is None:
            raise ValueError("Missing report representation")
        similarities = output.image.float() @ output.report.float().T / specification.temperature
        paired = F.cross_entropy(similarities, torch.arange(len(similarities), device=similarities.device))
        if specification.reversal_weight:
            if output.site_logits is None:
                raise ValueError("Missing adversarial site projection")
            site = F.cross_entropy(output.site_logits.float(), batch.institution)
    if reference is not None and specification.summary_weight:
        agreement = consistency(output.image.float(), batch.subtype, reference)
    total = (
        diagnosis
        + specification.subtype_weight * subtype
        + specification.paired_weight * paired
        + specification.summary_weight * agreement
        + specification.reversal_weight * site
    )
    return LossTerms(total, diagnosis, subtype, paired, agreement, site)


def rdp_epsilon(orders: Sequence[int], accumulated: Sequence[float], delta: float) -> tuple[float, int]:
    if not 0 < delta < 1 or not orders or len(orders) != len(accumulated):
        raise ValueError("Invalid Renyi ledger")
    if any(a <= 1 for a in orders) or any(not math.isfinite(x) or x < 0 for x in accumulated):
        raise ValueError("Invalid Renyi divergence")
    if max(accumulated) == 0:
        return 0.0, min(orders)
    return min(
        (cost - math.log(delta) / (order - 1), order) for order, cost in zip(orders, accumulated, strict=True)
    )


def gaussian_multiplier(settings: Exchange) -> float:
    lower = 0.0
    upper = 1.0

    def budget(sigma: float) -> float:
        return rdp_epsilon(
            settings.orders, [order / (2 * sigma**2) for order in settings.orders], settings.delta
        )[0]

    floor = -math.log(settings.delta) / (max(settings.orders) - 1)
    if floor >= settings.epsilon:
        raise ValueError("Increase the accountant order range for this target")
    while budget(upper) > settings.epsilon:
        upper *= 2
    for _ in range(64):
        middle = (lower + upper) / 2
        if budget(middle) > settings.epsilon:
            lower = middle
        else:
            upper = middle
    return upper


@dataclass(frozen=True)
class Ledger:
    rounds: int
    multiplier: float
    epsilon: float | None
    delta: float | None
    order: int | None


def cumulative_cost(settings: Exchange, rounds: int) -> Ledger:
    if rounds < 0:
        raise ValueError("Negative number of exchanges")
    if not settings.perturb:
        return Ledger(rounds, 0, None, None, None)
    scale = gaussian_multiplier(settings)
    penalties = [rounds * order / (2 * scale**2) for order in settings.orders]
    epsilon, order = rdp_epsilon(settings.orders, penalties, settings.delta)
    return Ledger(rounds, scale, epsilon, settings.delta, order)


def clip_local(means: ClassMeans, cap: float) -> Tensor:
    norms = torch.linalg.vector_norm(means.vectors, dim=1)
    occupied = norms[means.present]
    if not len(occupied):
        raise ValueError("Site supplied no class summaries")
    radius = torch.quantile(occupied.float(), 0.5).clamp(max=cap)
    factors = (radius / norms.clamp_min(1e-12)).clamp(max=1.0)
    return cast(Tensor, means.vectors * factors.unsqueeze(1))


@dataclass(frozen=True)
class Message:
    vectors: Tensor

    @property
    def payload_bytes(self) -> int:
        return self.vectors.nelement() * self.vectors.element_size()


def privatise(means: ClassMeans, exchange: Exchange) -> Message:
    if not exchange.perturb:
        return Message(means.vectors.detach().cpu().clone())
    clipped = clip_local(means, exchange.public_radius_cap).detach().cpu()
    sensitivity = 2 * exchange.public_radius_cap * math.sqrt(len(clipped))
    generator = torch.Generator().manual_seed(secrets.randbits(63))
    noise = torch.randn(clipped.shape, generator=generator, dtype=clipped.dtype)
    return Message(clipped + noise * (gaussian_multiplier(exchange) * sensitivity))


def aggregate(messages: Mapping[str, Message], public_weights: Mapping[str, float]) -> Tensor:
    if not messages or messages.keys() != public_weights.keys():
        raise ValueError("Every contributing site needs a fixed aggregation weight")
    first = next(iter(messages.values())).vectors
    result = torch.zeros_like(first, dtype=torch.float64)
    total = 0.0
    for site, message in messages.items():
        weight = public_weights[site]
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Invalid institutional weight")
        if message.vectors.shape != first.shape or not torch.isfinite(message.vectors).all():
            raise ValueError("Invalid class summary")
        result.add_(message.vectors.to(result), alpha=weight)
        total += weight
    return (result / total).to(first)


@torch.no_grad()
def weight_average(models: Mapping[str, nn.Module], sizes: Mapping[str, float]) -> None:
    if not models or sizes.keys() != models.keys():
        raise ValueError("Invalid averaging participants")
    parameters = {site: dict(model.named_parameters()) for site, model in models.items()}
    for name, parameter in next(iter(parameters.values())).items():
        if parameter.requires_grad:
            messages = {site: Message(mapping[name].detach().cpu()) for site, mapping in parameters.items()}
            mean = aggregate(messages, sizes)
            for mapping in parameters.values():
                mapping[name].copy_(mean)
