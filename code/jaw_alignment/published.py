from __future__ import annotations

import json
from functools import lru_cache
from importlib.resources import files
from typing import Any


@lru_cache(maxsize=1)
def published_cohorts() -> dict[str, Any]:
    source = files("jaw_alignment").joinpath("published_cohorts.json")
    data: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    return data


def disease_group(group: str) -> int:
    groups = published_cohorts()["table5"]
    if group not in groups:
        raise ValueError("Unknown Table 5 histopathology group")
    return int(groups[group]["tumour"])
