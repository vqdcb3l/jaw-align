from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .acquisition import MiniBatch
from .settings import Imaging, Language, Settings


class AxialWindow(nn.Module):
    def __init__(self, width: int, heads: int, window: int) -> None:
        super().__init__()
        self.window = window
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, width * 3)
        self.projection = nn.Linear(width, width)
        self.relative = nn.Parameter(torch.zeros(heads, window * 2 - 1))

    def forward(self, field: Tensor, axis: int) -> Tensor:
        lines = field.movedim(axis, -2)
        shape = lines.shape
        length, width = shape[-2:]
        extent = min(self.window, length)
        pad = (-length) % extent
        flat = lines.reshape(-1, length, width)
        padded = F.pad(flat, (0, 0, 0, pad))
        windows = padded.reshape(-1, extent, width)
        qkv = self.qkv(windows).reshape(-1, extent, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        coordinates = torch.arange(extent, device=field.device)
        offsets = coordinates[:, None] - coordinates[None, :] + self.window - 1
        bias = self.relative[:, offsets].unsqueeze(0)
        if pad:
            valid = torch.arange(length + pad, device=field.device) < length
            valid = valid.reshape(-1, extent).repeat(flat.shape[0], 1)
            bias = bias.masked_fill(~valid[:, None, None, :], float("-inf"))
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        output = attended.transpose(1, 2).reshape(-1, extent, width)
        output = self.projection(output).reshape(flat.shape[0], -1, width)
        return cast(Tensor, output[:, :length].reshape(shape).movedim(-2, axis))


class OrthogonalBlock(nn.Module):
    def __init__(self, width: int, heads: int, image: Imaging) -> None:
        super().__init__()
        self.axis_norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(3)])
        self.attention = nn.ModuleList([AxialWindow(width, heads, image.window) for _ in range(3)])
        self.channel_mix = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, image.expansion * width),
            nn.GELU(),
            nn.Linear(image.expansion * width, width),
        )

    def forward(self, field: Tensor) -> Tensor:
        for axis, (norm, attention) in enumerate(zip(self.axis_norms, self.attention, strict=True), 1):
            field = field + attention(norm(field), axis)
        return cast(Tensor, field + self.channel_mix(field))


class ImageTower(nn.Module):
    def __init__(self, image: Imaging) -> None:
        super().__init__()
        first = image.widths[0]
        self.patch_embed = nn.Conv3d(1, first, image.patch, stride=image.patch)
        self.modality = nn.Embedding(2, first)
        self.stages = nn.ModuleList()
        self.downsample = nn.ModuleList()
        for index, (width, heads, depth) in enumerate(
            zip(image.widths, image.heads, image.depths, strict=True)
        ):
            self.stages.append(nn.Sequential(*(OrthogonalBlock(width, heads, image) for _ in range(depth))))
            if index + 1 < len(image.widths):
                self.downsample.append(nn.Conv3d(width, image.widths[index + 1], 3, stride=2, padding=1))
        self.final = nn.LayerNorm(image.widths[-1])

    def forward(self, volume: Tensor, modality: Tensor) -> Tensor:
        field = self.patch_embed(volume).movedim(1, -1)
        field = field + self.modality(modality)[:, None, None, None, :]
        for index, stage in enumerate(self.stages):
            field = stage(field)
            if index < len(self.downsample):
                field = self.downsample[index](field.movedim(-1, 1)).movedim(1, -1)
        return cast(Tensor, self.final(field.mean(dim=(1, 2, 3))))


class ConvolutionalTower(nn.Module):
    def __init__(self, image: Imaging) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = 1
        for width in image.widths:
            layers.extend(
                [
                    nn.Conv3d(channels, width, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(1, width),
                    nn.GELU(),
                ]
            )
            channels = width
        self.convolutions = nn.Sequential(*layers)
        self.modality = nn.Embedding(2, channels)

    def forward(self, volume: Tensor, modality: Tensor) -> Tensor:
        return cast(Tensor, self.convolutions(volume).mean(dim=(2, 3, 4)) + self.modality(modality))


class ReportTower(nn.Module):
    def __init__(self, text: Language) -> None:
        super().__init__()
        self.words = nn.Embedding(text.vocabulary, text.width)
        self.positions = nn.Embedding(text.length, text.width)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                text.width,
                text.heads,
                text.feedforward,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(text.layers)
        )
        self.norm = nn.LayerNorm(text.width)
        self.requires_grad_(False)

    def forward(self, tokens: Tensor, valid: Tensor) -> Tensor:
        positions = torch.arange(tokens.size(1), device=tokens.device)
        representation = self.words(tokens) + self.positions(positions)
        for layer in self.layers:
            representation = layer(representation, src_key_padding_mask=~valid)
        return cast(Tensor, self.norm(representation[:, 0]))


def reverse_gradient(features: Tensor) -> Tensor:
    return features.detach() + (features.detach() - features)


@dataclass(frozen=True)
class Encoded:
    image: Tensor
    tumour_logit: Tensor
    subtype_logits: Tensor
    report: Tensor | None
    site_logits: Tensor | None


class LocalModel(nn.Module):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        joint = settings.loss.dimensions
        width = settings.image.widths[-1]
        self.image: nn.Module
        if settings.train.backbone == "axial":
            self.image = ImageTower(settings.image)
        else:
            self.image = ConvolutionalTower(settings.image)
        self.image_projection = nn.Sequential(nn.Linear(width, joint), nn.LayerNorm(joint))
        self.binary = nn.Linear(joint, 1)
        self.histology = nn.Linear(joint, settings.loss.classes)
        self.report: ReportTower | None = None
        self.report_projection: nn.Linear | None = None
        self.institution: nn.Linear | None = None
        if settings.loss.paired_weight:
            self.report = ReportTower(settings.text)
            self.report_projection = nn.Linear(settings.text.width, joint)
            if settings.loss.reversal_weight:
                self.institution = nn.Linear(joint, 5)

    def forward(self, batch: MiniBatch, paired: bool = True) -> Encoded:
        features = self.image_projection(self.image(batch.volume, batch.modality))
        image = F.normalize(features, dim=1)
        report = None
        site_logits = None
        if paired and self.report is not None and self.report_projection is not None:
            if batch.reports is None or batch.valid_tokens is None:
                raise ValueError("Report tokens are required for paired optimisation")
            with torch.no_grad():
                self.report.eval()
                teacher = self.report(batch.reports, batch.valid_tokens)
            report = F.normalize(self.report_projection(teacher), dim=1)
            if self.institution is not None:
                site_logits = self.institution(reverse_gradient(report))
        return Encoded(image, self.binary(features).flatten(), self.histology(features), report, site_logits)

    def initialise(self, image: Path | None, report: Path | None, settings: Settings) -> None:
        if settings.train.initialisation == "pretrained":
            if image is None:
                raise ValueError("Supply compatible volumetric encoder weights")
            self.image.load_state_dict(torch.load(image, map_location="cpu", weights_only=True), strict=True)
        if self.report is not None:
            if report is None:
                raise ValueError("Supply compatible frozen clinical encoder weights")
            self.report.load_state_dict(
                torch.load(report, map_location="cpu", weights_only=True), strict=True
            )
