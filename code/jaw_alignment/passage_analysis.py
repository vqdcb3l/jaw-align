from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.stats import norm

from .discrimination import Vector
from .scorebook import bounded_float, table_rows, unique_keys
from .series import code_value

READOUTS = ("contraction", "protease_fold", "ligand_ratio", "positive_cells")
CONDITIONS = ("vehicle", "wild_type", "mutant", "agonist")


@dataclass(frozen=True)
class Passage:
    block: str
    condition: str
    contraction: float
    protease_fold: float
    ligand_ratio: float
    positive_cells: float


def read_passages(path: Path) -> list[Passage]:
    rows = table_rows(path, {"passage", "condition", *READOUTS})
    unique_keys((r["passage"], r["condition"]) for r in rows)
    result = []
    for row in rows:
        if row["condition"] not in CONDITIONS:
            raise ValueError("Unknown assay condition")
        result.append(
            Passage(
                code_value(row["passage"]),
                row["condition"],
                bounded_float(row["contraction"], 0, 100),
                bounded_float(row["protease_fold"], 0, math.inf),
                bounded_float(row["ligand_ratio"], 0, math.inf),
                bounded_float(row["positive_cells"], 0, math.inf),
            )
        )
    return result


@dataclass(frozen=True)
class MixedContrast:
    difference: float
    standard_error: float
    p_value: float
    residual_variance: float
    passage_variance: float
    estimates: dict[str, float]
    variance_at_search_boundary: bool


class PassageDesign:
    def __init__(self, rows: Sequence[Passage]) -> None:
        if set(r.condition for r in rows) != set(CONDITIONS):
            raise ValueError("All four assay conditions are required")
        blocks: dict[str, list[int]] = defaultdict(list)
        x = np.zeros((len(rows), len(CONDITIONS)))
        for i, row in enumerate(rows):
            blocks[row.block].append(i)
            x[i, CONDITIONS.index(row.condition)] = 1
        if len(blocks) < 2 or len(rows) <= x.shape[1] or max(map(len, blocks.values())) < 2:
            raise ValueError("Passage variance requires replicated passages and conditions")
        self.x = x
        self.df = len(rows) - x.shape[1]
        self.blocks = [np.asarray(indices) for indices in blocks.values()]

    def whitened_product(self, data: NDArray[np.float64], ratio: float) -> NDArray[np.float64]:
        scaled = data.copy()
        for indices in self.blocks:
            size = len(indices)
            shrink = ratio / (1 + ratio * size)
            scaled[indices] -= shrink * data[indices].sum(axis=0)
        return scaled

    def profile(self, y: Vector, ratio: float) -> tuple[float, Vector, NDArray[np.float64], float]:
        precision_x = self.whitened_product(self.x, ratio)
        info = self.x.T @ precision_x
        factor = cho_factor(info, lower=True)
        covariance = cho_solve(factor, np.eye(len(CONDITIONS)))
        beta = covariance @ (precision_x.T @ y)
        residual = y - self.x @ beta
        residual_variance = float(residual @ self.whitened_product(residual, ratio)) / self.df
        if residual_variance <= np.finfo(float).tiny:
            raise ValueError("No estimable within-passage residual variance")
        block_logdet = sum(math.log1p(ratio * len(indices)) for indices in self.blocks)
        info_logdet = float(2 * np.log(np.diag(factor[0])).sum())
        criterion = self.df * math.log(residual_variance) + block_logdet + info_logdet
        return criterion, beta, covariance, residual_variance

    def fit(self, y: Vector) -> MixedContrast:
        def objective(log_ratio: float) -> float:
            return self.profile(y, math.exp(log_ratio))[0]

        result = minimize_scalar(objective, bounds=(-18.0, 18.0), method="bounded")
        if not result.success:
            raise RuntimeError("Random-intercept variance search failed")
        upper = math.exp(18.0)
        ratio = min([0.0, math.exp(result.x), upper], key=lambda r: self.profile(y, r)[0])
        _, beta, covariance, residual = self.profile(y, ratio)
        c = np.array([0.0, -1.0, 1.0, 0.0])
        difference = float(c @ beta)
        se = math.sqrt(float(c @ covariance @ c) * residual)
        return MixedContrast(
            difference,
            se,
            float(2 * norm.sf(abs(difference) / se)),
            residual,
            residual * ratio,
            dict(zip(CONDITIONS, map(float, beta), strict=True)),
            ratio in {0.0, upper},
        )


def passage_report(rows: Sequence[Passage]) -> dict[str, Any]:
    design = PassageDesign(rows)
    summaries: dict[str, Any] = {}
    for field in READOUTS:
        y = np.asarray([getattr(r, field) for r in rows], dtype=float)
        summaries[field] = asdict(design.fit(y))
    return {
        "passages": len({r.block for r in rows}),
        "per_condition": {c: sum(r.condition == c for r in rows) for c in CONDITIONS},
        "mutant_minus_wild_type": summaries,
    }
