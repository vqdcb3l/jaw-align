from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from .acquisition import ClinicalVocabulary
from .encoders import LocalModel
from .local_fit import Participant, set_seed
from .rounds import Inputs, atomic_json, file_digest, restore_rng, rng_state, save_state, site_weights
from .series import load_lesions, partition, taxonomy
from .settings import Settings
from .summaries import cumulative_cost, privatise


@dataclass(frozen=True)
class SiteProcess:
    rank: int
    world: int
    site: str
    device: torch.device

    @classmethod
    def current(cls, settings: Settings, device: str) -> SiteProcess:
        if not dist.is_initialized():
            raise RuntimeError("Site processes require a process group")
        rank = dist.get_rank()
        world = dist.get_world_size()
        if world != len(settings.train.sites):
            raise ValueError("Assign one process per declared contributor")
        if device == "cuda":
            index = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(index)
            selected = torch.device("cuda", index)
        else:
            selected = torch.device(device)
        return cls(rank, world, settings.train.sites[rank], selected)


class SiteSession:
    def __init__(self, settings: Settings, inputs: Inputs, process: SiteProcess) -> None:
        if settings.train.strategy != "summaries":
            raise ValueError("The site process entry point exchanges class summaries only")
        with inputs.dictionary.open(encoding="utf-8") as stream:
            dictionary = taxonomy(stream, settings.loss.classes)
        records = load_lesions(inputs.manifest, dictionary, read_reports=bool(settings.loss.paired_weight))
        if any(r.site != process.site for r in records):
            raise ValueError("A rank-local manifest contains records from another contributor")
        if settings.train.exclude_scanner != "none":
            if any(not r.scanner for r in records):
                raise ValueError("Scanner holdout requires locally recorded families")
            records = tuple(r for r in records if r.scanner != settings.train.exclude_scanner)
        folds = partition(records, process.site, settings.train.held_fraction, settings.train.seed)
        vocabulary = None
        if settings.loss.paired_weight:
            if inputs.vocabulary is None:
                raise ValueError("Missing clinical vocabulary")
            vocabulary = ClinicalVocabulary.load(inputs.vocabulary, settings.text)
        set_seed(settings.train.seed)
        model = LocalModel(settings)
        model.initialise(inputs.image_weights, inputs.report_weights, settings)
        self.client = Participant(process.site, model, folds, vocabulary, settings, process.device)
        self.process = process
        self.settings = settings
        weights = site_weights(inputs.site_weights, settings.train.sites)
        self.weight_fraction = weights[process.site] / sum(weights.values())
        self.shared: torch.Tensor | None = None
        self.completed = 0
        self.bytes_sent = 0
        self.published = 0
        self.last_message: torch.Tensor | None = None
        self.input_hashes = {k: file_digest(v) for k, v in vars(inputs).items() if v is not None}

    def step(self) -> None:
        if self.completed >= self.settings.train.rounds:
            raise ValueError("Round budget exhausted")
        number = self.completed + 1
        if not self.client.stopped:
            if self.shared is not None:
                self.client.select_summary_weight(number, self.shared)
            self.client.train_round(number, self.shared)
            message = privatise(self.client.summaries(), self.settings.exchange)
            self.last_message = message.vectors
            self.published += 1
            self.client.assess()
        if self.last_message is None:
            raise RuntimeError("Local participant has no summary")
        collective_device = self.process.device if dist.get_backend() == "nccl" else torch.device("cpu")
        outgoing = self.last_message.to(device=collective_device, dtype=torch.float64) * self.weight_fraction
        self.bytes_sent += outgoing.numel() * outgoing.element_size()
        dist.all_reduce(outgoing, op=dist.ReduceOp.SUM)
        self.shared = outgoing.cpu().float()
        self.completed = number

    def state(self) -> dict[str, Any]:
        return {
            "round": self.completed,
            "seed": self.settings.train.seed,
            "settings": asdict(self.settings),
            "site": self.process.site,
            "input_digests": self.input_hashes,
            "rng": rng_state(),
            "client": self.client.state(),
            "shared": self.shared,
            "message": self.last_message,
            "payload": self.bytes_sent,
            "releases": self.published,
        }

    def save(self, root: Path) -> None:
        filename = f"round-{self.completed:04d}.pt"
        root.mkdir(parents=True, exist_ok=True)
        save_state(root / filename, self.state())
        dist.barrier()
        atomic_json(root / "local-round.json", {"round": self.completed, "file": filename})
        dist.barrier()

    def restore(self, root: Path, number: int) -> None:
        filename = root / f"round-{number:04d}.pt"
        state = torch.load(filename, map_location="cpu", weights_only=True)
        if state["round"] != number or state["site"] != self.process.site:
            raise ValueError("Selected round does not belong to the local site")
        if state["settings"] != asdict(self.settings) or state["input_digests"] != self.input_hashes:
            raise ValueError("Rank-local experiment changed since the saved round")
        self.client.restore(state["client"])
        set_seed(state["seed"])
        restore_rng(state["rng"])
        self.completed = number
        self.shared = state["shared"]
        self.last_message = state["message"]
        self.bytes_sent = state["payload"]
        self.published = state["releases"]

    def finish(self, root: Path) -> None:
        atomic_json(
            root / "local-summary.json",
            {
                "rounds": self.completed,
                "summary_payload_before_collective_framing": self.bytes_sent,
                "new_releases": self.published,
                "conditional_accounting": asdict(cumulative_cost(self.settings.exchange, self.published)),
            },
        )


def rank_training(settings: Settings, inputs: Inputs, device: str, output: Path, restart: int | None) -> None:
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group(backend="nccl" if device == "cuda" else "gloo")
    try:
        process = SiteProcess.current(settings, device)
        local_inputs = Inputs(
            inputs.manifest / process.site / "series.csv",
            inputs.dictionary,
            inputs.vocabulary,
            inputs.image_weights,
            inputs.report_weights,
            inputs.site_weights,
        )
        session = SiteSession(settings, local_inputs, process)
        root = output / process.site
        root.mkdir(parents=True, exist_ok=True)
        lock = root / "local-training.lock"
        with lock.open("x", encoding="utf-8"):
            try:
                if restart is not None:
                    session.restore(root, restart)
                elif any(root.glob("round-*.pt")):
                    raise ValueError("Choose an explicit common restart round")
                while session.completed < settings.train.rounds:
                    session.step()
                    session.save(root)
                session.finish(root)
            finally:
                lock.unlink(missing_ok=True)
    finally:
        if owns_group:
            dist.destroy_process_group()
