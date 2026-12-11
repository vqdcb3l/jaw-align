from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import Boundaries, confusion
from .discrimination import auc, delong
from .scorebook import binary_field, bounded_float, table_rows, unique_keys
from .series import code_value
from .silent_window import distribution, rate

ARMS = ("unaided", "after", "before")


@dataclass(frozen=True)
class Read:
    reader: str
    lesion: str
    arm: str
    probability: float
    model: float
    outcome: int
    seconds: float
    period: int
    day: int
    specialty: str


def read_panel(path: Path) -> list[Read]:
    fields = {
        "reader",
        "lesion",
        "arm",
        "probability",
        "model",
        "outcome",
        "seconds",
        "period",
        "day",
        "specialty",
    }
    result = []
    for row in table_rows(path, fields):
        if row["arm"] not in ARMS or int(row["period"]) not in (1, 2, 3) or int(row["day"]) < 0:
            raise ValueError("Invalid reader arm or session")
        result.append(
            Read(
                code_value(row["reader"]),
                code_value(row["lesion"]),
                row["arm"],
                bounded_float(row["probability"], 0, 1),
                bounded_float(row["model"], 0, 1),
                binary_field(row["outcome"]),
                bounded_float(row["seconds"], 0, math.inf),
                int(row["period"]),
                int(row["day"]),
                code_value(row["specialty"]),
            )
        )
    unique_keys((r.reader, r.arm, r.lesion) for r in result)
    return result


class Panel:
    def __init__(self, rows: Sequence[Read], washout: int = 28) -> None:
        if not rows or washout < 0:
            raise ValueError("Invalid reading study")
        self.readers: dict[str, dict[str, dict[str, Read]]] = defaultdict(lambda: defaultdict(dict))
        self.truth: dict[str, tuple[int, float]] = {}
        self.specialty: dict[str, str] = {}
        for row in rows:
            if row.lesion in self.readers[row.reader][row.arm]:
                raise ValueError("Ambiguous reader observation")
            self.readers[row.reader][row.arm][row.lesion] = row
            if self.truth.setdefault(row.lesion, (row.outcome, row.model)) != (row.outcome, row.model):
                raise ValueError("Model score or endpoint changed across readers")
            if self.specialty.setdefault(row.reader, row.specialty) != row.specialty:
                raise ValueError("Reader specialty changes between arms")
        self.cases = sorted(self.truth)
        for arms in self.readers.values():
            if set(arms) != set(ARMS):
                raise ValueError("Incomplete crossover arms")
            periods = {}
            for arm, readings in arms.items():
                if set(readings) != self.truth.keys():
                    raise ValueError("The reading study needs a common case set")
                sessions = {r.period for r in readings.values()}
                if len(sessions) != 1:
                    raise ValueError("Reader arm spans different assigned periods")
                period = sessions.pop()
                if period in periods:
                    raise ValueError("Different arms share a reader period")
                days = [r.day for r in readings.values()]
                periods[period] = (min(days), max(days), arm)
            for period in (1, 2):
                if periods[period + 1][0] - periods[period][1] < washout:
                    raise ValueError("Reading sessions violate the washout interval")

    def consensus(self, arm: str) -> list[float]:
        return [
            float(np.mean([arms[arm][case].probability for arms in self.readers.values()]))
            for case in self.cases
        ]

    def per_reader(self) -> list[dict[str, Any]]:
        result = []
        labels = [self.truth[case][0] for case in self.cases]
        for reader, arms in self.readers.items():
            for arm in ARMS:
                scores = [arms[arm][case].probability for case in self.cases]
                seconds = [arms[arm][case].seconds for case in self.cases]
                result.append(
                    {
                        "reader": reader,
                        "specialty": self.specialty[reader],
                        "arm": arm,
                        "auc": auc(labels, scores),
                        "seconds": distribution(seconds),
                    }
                )
        return result

    def change_counts(self, arm: str) -> dict[str, Any]:
        if arm not in {"before", "after"}:
            raise ValueError("Select an assisted arm")
        transitions = np.zeros((2, 2), dtype=np.int64)
        for arms in self.readers.values():
            for key in self.cases:
                reference = self.truth[key][0]
                own = int((arms["unaided"][key].probability >= 0.5) == reference)
                assisted = int((arms[arm][key].probability >= 0.5) == reference)
                transitions[own, assisted] += 1
        return {
            "wrong_to_correct": rate(int(transitions[0, 1]), int(transitions.sum())),
            "correct_to_wrong": rate(int(transitions[1, 0]), int(transitions.sum())),
            "stayed_wrong": int(transitions[0, 0]),
            "stayed_correct": int(transitions[1, 1]),
        }

    def analyse(self, rule: Boundaries) -> dict[str, Any]:
        y = [self.truth[k][0] for k in self.cases]
        model = [self.truth[k][1] for k in self.cases]
        scores = {arm: self.consensus(arm) for arm in ARMS}
        review = rule.labels(model) == 1
        team = np.where(review, scores["unaided"], model)
        estimates = {k: auc(y, v) for k, v in scores.items()}
        estimates["model"] = auc(y, model)
        estimates["deferred"] = auc(y, team)
        operating = confusion(y, np.asarray(scores["unaided"]) >= 0.5)
        contrasts = {}
        if min(sum(y), len(y) - sum(y)) >= 2:
            for arm in ("before", "after"):
                contrasts[arm] = asdict(delong(y, scores[arm], scores["unaided"]))
        return {
            "readers": len(self.readers),
            "lesions": len(y),
            "tumours": sum(y),
            "consensus_areas": estimates,
            "unaided_operating": asdict(operating),
            "deferred_reader_cases": int(review.sum()),
            "paired_to_unaided": contrasts,
            "change_after": self.change_counts("after"),
            "change_before": self.change_counts("before"),
            "individual": self.per_reader(),
        }
