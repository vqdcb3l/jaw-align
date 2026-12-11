from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

from omegaconf import OmegaConf


@dataclass(frozen=True)
class Imaging:
    edge: int
    spacing: float
    patch: int
    widths: tuple[int, ...]
    heads: tuple[int, ...]
    depths: tuple[int, ...]
    window: int
    expansion: int

    def validate(self) -> None:
        if self.edge < self.patch or self.edge % self.patch:
            raise ValueError("The patch stride must divide the crop edge")
        if not (len(self.widths) == len(self.heads) == len(self.depths)):
            raise ValueError("Each image stage needs a width, depth and head count")
        if not self.widths or min(self.depths) < 1:
            raise ValueError("The encoder needs at least one block per stage")
        for width, heads in zip(self.widths, self.heads, strict=True):
            if width % heads:
                raise ValueError("Head count must divide the stage width")


@dataclass(frozen=True)
class Language:
    vocabulary: int
    length: int
    width: int
    heads: int
    layers: int
    feedforward: int
    lowercase: bool
    token_limit: int

    def validate(self) -> None:
        if self.width % self.heads:
            raise ValueError("Report head count must divide the embedding width")
        if not 2 <= self.token_limit <= self.length or self.vocabulary < 4:
            raise ValueError("Insufficient space for report boundary symbols")


@dataclass(frozen=True)
class Objective:
    dimensions: int
    classes: int
    temperature: float
    paired_weight: float
    summary_candidates: tuple[float, ...]
    summary_weight: float
    reversal_weight: float
    subtype_weight: float


@dataclass(frozen=True)
class LocalSchedule:
    rounds: int
    freeze_after: int
    batch: int
    accumulate: int
    epochs: int
    lr: float
    decay: float
    patience: int
    seed: int
    held_fraction: float
    sites: tuple[str, ...]
    precision: str
    initialisation: str
    strategy: str
    backbone: str
    exclude_scanner: str

    def validate(self) -> None:
        if self.exclude_scanner not in {"none", "V1", "V2", "V3", "V4"}:
            raise ValueError("Unrecognised withheld scanner family")
        if self.precision not in {"float32", "bfloat16"}:
            raise ValueError("Unsupported arithmetic precision")
        if self.initialisation not in {"pretrained", "scratch"}:
            raise ValueError("Unknown initialisation policy")
        if self.strategy not in {"summaries", "weights", "pooled", "local"}:
            raise ValueError("Unknown training comparison")
        if self.backbone not in {"axial", "convolutional"}:
            raise ValueError("Unknown volume encoder")
        if not self.sites or len(set(self.sites)) != len(self.sites):
            raise ValueError("Contributors must form a nonempty unique site list")
        if not set(self.sites).issubset("ABCDE"):
            raise ValueError("Only development sites may contribute updates")
        if not 0 < self.held_fraction < 1:
            raise ValueError("Held fraction must lie inside the unit interval")
        if self.strategy == "local" and len(self.sites) != 1:
            raise ValueError("Local comparison requires exactly one contributor")


@dataclass(frozen=True)
class Exchange:
    perturb: bool
    epsilon: float
    delta: float
    public_radius_cap: float
    orders: tuple[int, ...]

    def validate(self) -> None:
        if not 0 < self.delta < 1 or min(self.orders) <= 1:
            raise ValueError("Invalid accountant orders or failure probability")


@dataclass(frozen=True)
class Settings:
    image: Imaging
    text: Language
    loss: Objective
    train: LocalSchedule
    exchange: Exchange

    def validate(self) -> None:
        self.image.validate()
        self.text.validate()
        self.train.validate()
        self.exchange.validate()
        candidates = self.loss.summary_candidates
        if (
            not candidates
            or any(x <= 0 or not math.isfinite(x) for x in candidates)
            or len(set(candidates)) != len(candidates)
        ):
            raise ValueError("Summary tuning needs distinct positive finite candidates")
        if self.loss.classes < 2:
            raise ValueError("At least two histological classes are required")
        if self.loss.dimensions < 2:
            raise ValueError("Alignment needs at least two coordinates")


Section = TypeVar("Section", Imaging, Language, Objective, LocalSchedule, Exchange)


def section(kind: type[Section], values: dict[str, Any]) -> Section:
    expected = {item.name for item in fields(kind)}
    if set(values) != expected:
        raise ValueError(f"Invalid fields in {kind.__name__}: {sorted(set(values) ^ expected)}")
    nonnegative = {
        "paired_weight",
        "summary_weight",
        "reversal_weight",
        "freeze_after",
        "seed",
        "decay",
        "subtype_weight",
    }
    converted = {}
    for name, value in values.items():
        if isinstance(value, list):
            value = tuple(value)
        if type(value) in (int, float):
            if not math.isfinite(value) or value < 0 or (value == 0 and name not in nonnegative):
                raise ValueError(f"Invalid configuration value for {name}")
        converted[name] = value
    return kind(**converted)


def read_settings(path: Path, overrides: list[str] | None = None) -> Settings:
    source = OmegaConf.load(path)
    merged = OmegaConf.merge(source, OmegaConf.from_dotlist(overrides or []))
    values = OmegaConf.to_container(merged, resolve=True)
    if not isinstance(values, dict) or set(values) != {"image", "text", "loss", "train", "exchange"}:
        raise ValueError("Expected the five training sections")
    result = Settings(
        section(Imaging, values["image"]),
        section(Language, values["text"]),
        section(Objective, values["loss"]),
        section(LocalSchedule, values["train"]),
        section(Exchange, values["exchange"]),
    )
    result.validate()
    return result
