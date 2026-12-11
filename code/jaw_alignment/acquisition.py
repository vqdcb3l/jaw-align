from __future__ import annotations

import math
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.ndimage import affine_transform
from torch import Tensor
from torch.utils.data import Dataset

from .series import Lesion, numeric_series
from .settings import Imaging, Language


def physical_crop(
    series: NDArray[np.float32],
    spacing: Sequence[float],
    centre: Sequence[float],
    edge: int,
    pitch: float,
) -> NDArray[np.float32]:
    if len(spacing) != series.ndim or len(centre) != series.ndim:
        raise ValueError("Metadata rank disagrees with the source series")
    if min(spacing) <= 0 or pitch <= 0 or edge < 1:
        raise ValueError("Invalid sampling lattice")
    centre_array = np.asarray(centre, dtype=np.float64)
    if np.any(centre_array < 0) or np.any(centre_array > np.asarray(series.shape) - 1):
        raise ValueError("Bounding-box centre lies outside the source field")
    scale = pitch / np.asarray(spacing)
    offset = centre_array - (edge - 1) * 0.5 * scale
    field = affine_transform(
        series,
        np.diag(scale),
        offset=offset,
        output_shape=(edge,) * series.ndim,
        order=1,
        mode="nearest",
        prefilter=False,
    )
    return np.asarray(field, dtype=np.float32)


def normalise(volume: NDArray[np.float32]) -> NDArray[np.float32]:
    mean = float(np.mean(volume, dtype=np.float64))
    spread = float(np.std(volume, dtype=np.float64))
    return np.asarray((volume - mean) / max(spread, 1e-6), dtype=np.float32)


def crop_lesion(item: Lesion, settings: Imaging) -> Tensor:
    field = numeric_series(item)
    dimensions = field.ndim
    crop = physical_crop(
        field, item.spacing[-dimensions:], item.centre[-dimensions:], settings.edge, settings.spacing
    )
    normal = torch.from_numpy(normalise(crop))
    if dimensions == 2:
        normal = normal.unsqueeze(0).expand(settings.edge, -1, -1)
    return normal.unsqueeze(0)


class ClinicalVocabulary:
    def __init__(self, tokens: Sequence[str], settings: Language) -> None:
        if len(tokens) != settings.vocabulary or len(set(tokens)) != len(tokens):
            raise ValueError("Invalid clinical vocabulary size or duplicate wordpiece")
        self.indices = {token: i for i, token in enumerate(tokens)}
        self.settings = settings
        required = {"[PAD]", "[CLS]", "[SEP]", "[UNK]"}
        if not required.issubset(self.indices) or any(not t for t in tokens):
            raise ValueError("Vocabulary lacks required report symbols")
        self.pad = self.indices["[PAD]"]

    @classmethod
    def load(cls, path: Path, settings: Language) -> ClinicalVocabulary:
        return cls(path.read_text(encoding="utf-8").splitlines(), settings)

    def words(self, text: str) -> list[str]:
        text = unicodedata.normalize("NFKC", text)
        if self.settings.lowercase:
            text = text.lower()
        result: list[str] = []
        word: list[str] = []
        for char in text:
            category = unicodedata.category(char)
            if char.isspace() or category.startswith(("P", "S", "C")):
                if word:
                    result.append("".join(word))
                    word.clear()
                if category.startswith(("P", "S")):
                    result.append(char)
            else:
                word.append(char)
        if word:
            result.append("".join(word))
        return result

    def pieces(self, word: str) -> list[int]:
        unknown = self.indices["[UNK]"]
        if len(word) > 100:
            return [unknown]
        result: list[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            while end > start:
                fragment = word[start:end]
                candidate = fragment if start == 0 else "##" + fragment
                if candidate in self.indices:
                    break
                end -= 1
            if start == end:
                return [unknown]
            result.append(self.indices[candidate])
            start = end
        return result

    def encode(self, text: str) -> Tensor:
        if not text.strip():
            raise ValueError("Empty histopathological report")
        capacity = self.settings.token_limit - 2
        ids: list[int] = []
        for word in self.words(text):
            ids.extend(self.pieces(word))
            if len(ids) >= capacity:
                break
        sentence = [self.indices["[CLS]"], *ids[:capacity], self.indices["[SEP]"]]
        return torch.tensor(sentence, dtype=torch.long)


@dataclass(frozen=True)
class Observation:
    volume: Tensor
    report: Tensor | None
    modality: int
    subtype: int
    tumour: int
    institution: int


class LesionStudy(Dataset[Observation]):
    def __init__(
        self,
        records: Sequence[Lesion],
        image: Imaging,
        vocabulary: ClinicalVocabulary | None,
    ) -> None:
        self.records = tuple(records)
        self.image = image
        self.vocabulary = vocabulary

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Observation:
        item = self.records[index]
        report = None
        if self.vocabulary is not None:
            if item.report is None:
                raise ValueError("A paired training lesion lacks its report")
            report = self.vocabulary.encode(item.report.read_text(encoding="utf-8"))
        return Observation(
            crop_lesion(item, self.image),
            report,
            int(item.modality == "panoramic"),
            item.subtype,
            item.tumour,
            ord(item.site) - ord("A"),
        )


@dataclass(frozen=True)
class MiniBatch:
    volume: Tensor
    reports: Tensor | None
    valid_tokens: Tensor | None
    modality: Tensor
    subtype: Tensor
    tumour: Tensor
    institution: Tensor

    def to(self, device: torch.device) -> MiniBatch:
        return MiniBatch(
            self.volume.to(device),
            None if self.reports is None else self.reports.to(device),
            None if self.valid_tokens is None else self.valid_tokens.to(device),
            self.modality.to(device),
            self.subtype.to(device),
            self.tumour.to(device),
            self.institution.to(device),
        )


def collate(items: Sequence[Observation], pad: int) -> MiniBatch:
    if not items:
        raise ValueError("Cannot collate an empty lesion batch")
    encoded = [item.report for item in items if item.report is not None]
    tokens: Tensor | None = None
    valid: Tensor | None = None
    if encoded:
        if len(encoded) != len(items):
            raise ValueError("Incomplete training pairs")
        tokens = torch.nn.utils.rnn.pad_sequence(encoded, batch_first=True, padding_value=pad)
        lengths = torch.tensor([t.numel() for t in encoded])
        valid = torch.arange(tokens.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    return MiniBatch(
        torch.stack([item.volume for item in items]),
        tokens,
        valid,
        torch.tensor([item.modality for item in items]),
        torch.tensor([item.subtype for item in items]),
        torch.tensor([item.tumour for item in items], dtype=torch.float32),
        torch.tensor([item.institution for item in items]),
    )


def batch_indices(size: int, batch: int, shuffle: bool, seed: int) -> list[list[int]]:
    if min(size, batch) < 1:
        raise ValueError("Expected nonempty collection and positive batch size")
    if shuffle:
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(size, generator=generator).tolist()
    else:
        order = list(range(size))
    return [order[i * batch : (i + 1) * batch] for i in range(math.ceil(size / batch))]
