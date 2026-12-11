from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .acquisition import ClinicalVocabulary
from .encoders import LocalModel
from .local_fit import LocalStats, Participant, merge_partitions, set_seed
from .series import eligible_scanners, load_lesions, partition, taxonomy
from .settings import Settings
from .summaries import Message, aggregate, cumulative_cost, privatise, weight_average


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    content = json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(content + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_state(path: Path, payload: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def rng_state() -> dict[str, Any]:
    numpy_rng: object = np.random.get_state(legacy=True)
    if not isinstance(numpy_rng, tuple):
        raise RuntimeError("Expected the seeded MT19937 tuple")
    return {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy_name": numpy_rng[0],
        "numpy_keys": torch.from_numpy(numpy_rng[1].astype(np.int64)),
        "numpy_rest": numpy_rng[2:],
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"].cpu())
    random.setstate(state["python"])
    keys = state["numpy_keys"].numpy().astype(np.uint32)
    np.random.set_state((state["numpy_name"], keys, *state["numpy_rest"]))
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


@dataclass(frozen=True)
class Inputs:
    manifest: Path
    dictionary: Path
    vocabulary: Path | None
    image_weights: Path | None
    report_weights: Path | None
    site_weights: Path


def site_weights(path: Path, sites: tuple[str, ...]) -> dict[str, float]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    output = {site: float(raw[site]) for site in sites}
    if any(not math.isfinite(v) or v <= 0 for v in output.values()):
        raise ValueError("Invalid predeclared institutional size")
    return output


class RoundArchive:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def pointer(self) -> Path:
        return self.root / "committed.json"

    def current(self) -> tuple[int, Path] | None:
        if not self.pointer().exists():
            return None
        reference = json.loads(self.pointer().read_text(encoding="utf-8"))
        number = int(reference["round"])
        name = str(reference["generation"])
        if Path(name).name != name or not name.startswith(f"round-{number:04d}-"):
            raise ValueError("Invalid committed round reference")
        folder = self.root / name
        if not folder.is_dir():
            raise ValueError("Incomplete committed round")
        return number, folder

    def commit(self, number: int, server: dict[str, Any], clients: Mapping[str, Participant]) -> None:
        folder = Path(tempfile.mkdtemp(prefix=f"round-{number:04d}-", dir=self.root))
        for site, client in clients.items():
            local = folder / site
            local.mkdir()
            save_state(local / "local.pt", client.state())
        save_state(folder / "exchange.pt", server)
        atomic_json(self.pointer(), {"round": number, "generation": folder.name})


class Federation:
    def __init__(self, settings: Settings, inputs: Inputs, device: torch.device) -> None:
        self.settings = settings
        self.inputs = inputs
        self.device = device
        set_seed(settings.train.seed)
        with inputs.dictionary.open(encoding="utf-8") as source:
            diagnoses = taxonomy(source, settings.loss.classes)
        records = eligible_scanners(
            load_lesions(
                inputs.manifest,
                diagnoses,
                settings.train.sites,
                read_reports=bool(settings.loss.paired_weight),
            ),
            settings.train.exclude_scanner,
        )
        vocabulary = None
        if settings.loss.paired_weight:
            if inputs.vocabulary is None:
                raise ValueError("Paired training needs the original clinical vocabulary")
            vocabulary = ClinicalVocabulary.load(inputs.vocabulary, settings.text)
        folds = {
            s: partition(records, s, settings.train.held_fraction, settings.train.seed)
            for s in settings.train.sites
        }
        self.weights = site_weights(inputs.site_weights, settings.train.sites)
        if settings.train.strategy == "pooled":
            if settings.loss.paired_weight:
                raise ValueError("The pooled ceiling is image-only")
            folds = {"pooled": merge_partitions(list(folds.values()))}
            self.weights = {"pooled": sum(self.weights.values())}
        self.clients = {}
        for site, split in folds.items():
            set_seed(settings.train.seed)
            model = LocalModel(settings)
            model.initialise(inputs.image_weights, inputs.report_weights, settings)
            self.clients[site] = Participant(site, model, split, vocabulary, settings, device)
        signature = {
            "settings": asdict(settings),
            "inputs": {k: file_digest(path) for k, path in vars(inputs).items() if path is not None},
        }
        self.signature = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        self.reference: Tensor | None = None
        self.messages: dict[str, Message] = {}
        self.releases: dict[str, int] = dict.fromkeys(self.clients, 0)
        self.payload_bytes = 0
        self.completed = 0

    def one_round(self) -> dict[str, LocalStats]:
        number = self.completed + 1
        if number > self.settings.train.rounds:
            raise ValueError("Training budget exhausted")
        active = {site: client for site, client in self.clients.items() if not client.stopped}
        if not active:
            raise ValueError("All sites have reached their local stopping criterion")
        if self.reference is not None:
            for client in active.values():
                client.select_summary_weight(number, self.reference)
        measurements = {site: c.train_round(number, self.reference) for site, c in active.items()}
        strategy = self.settings.train.strategy
        if strategy == "summaries":
            for site, client in active.items():
                message = privatise(client.summaries(), self.settings.exchange)
                self.messages[site] = message
                self.releases[site] += 1
                self.payload_bytes += message.payload_bytes
            self.reference = aggregate(self.messages, self.weights)
        elif strategy == "weights":
            weight_average({s: c.model for s, c in active.items()}, {s: self.weights[s] for s in active})
        self.completed = number
        return {s: LocalStats(*measurements[s], c.assess()) for s, c in active.items()}

    def summary(self) -> dict[str, Any]:
        return {
            "round": self.completed,
            "summary_uplink_bytes": self.payload_bytes,
            "site_releases": self.releases.copy(),
            "conditional_accounting": {
                site: asdict(cumulative_cost(self.settings.exchange, rounds))
                for site, rounds in self.releases.items()
                if rounds
            },
        }

    def commit(self, archive: RoundArchive) -> None:
        server = {
            "format": 1,
            "signature": self.signature,
            "seed": self.settings.train.seed,
            "round": self.completed,
            "summary_uplink_bytes": self.payload_bytes,
            "reference": self.reference,
            "messages": {s: m.vectors for s, m in self.messages.items()},
            "releases": self.releases,
            "rng": rng_state(),
        }
        archive.commit(self.completed, server, self.clients)

    def resume(self, archive: RoundArchive) -> None:
        committed = archive.current()
        if committed is None:
            raise ValueError("No committed training round")
        number, folder = committed
        server = torch.load(folder / "exchange.pt", map_location="cpu", weights_only=True)
        if server["format"] != 1 or server["signature"] != self.signature or server["round"] != number:
            raise ValueError("Saved experiment and current configuration disagree")
        states = {
            site: torch.load(folder / site / "local.pt", map_location="cpu", weights_only=True)
            for site in self.clients
        }
        for site, client in self.clients.items():
            client.restore(states[site])
        set_seed(int(server["seed"]))
        restore_rng(server["rng"])
        self.completed = number
        self.reference = server["reference"]
        self.releases = server["releases"]
        self.messages = {s: Message(t) for s, t in server["messages"].items()}
        self.payload_bytes = int(server["summary_uplink_bytes"])


def run_training(federation: Federation, output: Path, resume: bool) -> dict[str, Any]:
    archive = RoundArchive(output)
    lock = output / "training.lock"
    with lock.open("x", encoding="utf-8"):
        try:
            if resume:
                federation.resume(archive)
            elif archive.current() is not None:
                raise ValueError("Output already contains committed rounds")
            while federation.completed < federation.settings.train.rounds:
                if all(client.stopped for client in federation.clients.values()):
                    break
                federation.one_round()
                federation.commit(archive)
            summary = federation.summary()
            atomic_json(output / "round-summary.json", summary)
            return summary
        finally:
            lock.unlink(missing_ok=True)
