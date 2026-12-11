from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .calibration import Boundaries
from .calibration_grid import calibration_grid_report
from .cohort_audit import cohort_audit
from .cohort_tables import baseline_report, read_baseline, screening_flow
from .decision_theory import Costs, conditional_information, distribution_gap, information_limit
from .distributed import rank_training
from .heldout import external_validation
from .passage_analysis import passage_report, read_passages
from .reader_panel import Panel, read_panel
from .rounds import Federation, Inputs, RoundArchive, atomic_json, run_training
from .scorebook import (
    ScoreBook,
    morphology_contrast,
    operating_report,
    paired_report,
    subgroup_report,
    subtype_report,
)
from .series import accrual, load_lesions, taxonomy
from .service_review import adjudication_report, service_readiness
from .settings import Settings, read_settings
from .silent_window import read_window, window_report
from .transport import period_contrast


def add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--settings", type=Path, default=Path("protocol/jaw_rounds.yaml"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path)
    parser.add_argument("--image-weights", type=Path)
    parser.add_argument("--report-weights", type=Path)
    parser.add_argument("--site-sizes", type=Path, default=Path("protocol/site_sizes.json"))
    parser.add_argument("--comparisons", type=Path, default=Path("protocol/comparisons.json"))
    parser.add_argument("--variant", default="full")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.FIELD=VALUE")


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jaw-study", description="Local lesion training and aggregate research analyses"
    )
    sub = parser.add_subparsers(dest="action", required=True)
    train = sub.add_parser("rounds", help="Train local participants and commit a federation round")
    add_model_options(train)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--resume", action="store_true")
    ranked = sub.add_parser("site-rounds", help="Run a summary collective with one rank per development site")
    add_model_options(ranked)
    ranked.add_argument("--output", type=Path, required=True)
    ranked.add_argument("--restart-round", type=int)
    evaluate = sub.add_parser(
        "heldout", help="Grade a labelled reserved cohort using a named development participant"
    )
    add_model_options(evaluate)
    evaluate.add_argument("--evaluation-manifest", type=Path, help="Independent reserved-site series export")
    evaluate.add_argument("--archive", type=Path, required=True)
    evaluate.add_argument("--source-site", required=True)
    evaluate.add_argument("--test-sites", nargs="+", required=True)
    evaluate.add_argument(
        "--perturbation", default="original", choices=["original", "noise", "coarse_grid", "rotation"]
    )
    evaluate.add_argument("--replicates", type=int, default=2000)
    evaluate.add_argument("--output", type=Path, required=True)
    audit = sub.add_parser("cohort-check", help="Reconcile locally observed accrual with the manuscript")
    audit.add_argument(
        "--dataset",
        choices=["development", "held_out", "retrospective", "external", "silent_window", "reader_panel"],
        required=True,
    )
    audit.add_argument("--input", type=Path)
    audit.add_argument("--taxonomy", type=Path)
    audit.add_argument("--classes", type=int, default=12)
    audit.add_argument("--sites", nargs="+")
    audit.add_argument("--output", type=Path, required=True)
    counts = sub.add_parser("accrual")
    counts.add_argument("--taxonomy", type=Path, required=True)
    counts.add_argument("--classes", type=int, default=12)
    counts.add_argument("--input", type=Path, required=True)
    counts.add_argument("--output", type=Path, required=True)
    for name in (
        "scores",
        "paired",
        "subgroups",
        "subtypes",
        "window",
        "readers",
        "passages",
        "screening",
        "baseline",
        "appendix",
        "cutoffs",
        "transport",
        "case-review",
        "readiness",
    ):
        analysis = sub.add_parser(name)
        analysis.add_argument("--input", type=Path, required=True)
        analysis.add_argument("--output", type=Path, required=True)
        if name == "transport":
            analysis.add_argument("--periods", nargs=2, required=True)
        if name in {"paired", "subgroups", "scores", "transport"}:
            analysis.add_argument("--variant", default="full")
            analysis.add_argument("--sites", nargs="+")
        if name in {"paired", "scores", "transport"}:
            analysis.add_argument("--replicates", type=int, default=2000)
            analysis.add_argument("--seed", type=int, default=71)
        if name == "paired":
            analysis.add_argument("--against", required=True)
        if name == "cutoffs":
            analysis.add_argument("--thresholds", nargs="+", type=float, required=True)
        if name == "window":
            analysis.add_argument("--period-ends", nargs="+", type=int, required=True)
            analysis.add_argument("--reference-review", type=float)
    return parser


def model_inputs(args: argparse.Namespace) -> tuple[Settings, Inputs]:
    variants = json.loads(args.comparisons.read_text(encoding="utf-8"))
    if args.variant not in variants:
        raise ValueError("Unknown training comparison")
    settings = read_settings(args.settings, [*variants[args.variant], *args.set])
    inputs = Inputs(
        args.manifest,
        args.taxonomy,
        args.vocabulary,
        args.image_weights,
        args.report_weights,
        args.site_sizes,
    )
    return settings, inputs


def build_federation(args: argparse.Namespace) -> Federation:
    settings, inputs = model_inputs(args)
    return Federation(settings, inputs, torch.device(args.device))


def theory_report(path: Path) -> dict[str, Any]:
    values = json.loads(path.read_text(encoding="utf-8"))
    costs = Costs(**values["costs"])
    information = conditional_information(values["joint_histogram"])
    divergence, risk = distribution_gap(values["site_histograms"], values["site_weights"])
    return {
        "conditional_information_nats": information,
        "eq1": information_limit(information),
        "eq2": asdict(costs.printed_cutoffs(values["prevalence"])),
        "eq3": costs.routine_bound(),
        "mean_kl": divergence,
        "eq4": risk,
    }


def analyse(args: argparse.Namespace) -> dict[str, Any]:
    rule = Boundaries()
    if args.action == "heldout":
        return external_validation(
            build_federation(args),
            RoundArchive(args.archive),
            args.source_site,
            args.test_sites,
            args.variant,
            args.perturbation,
            args.replicates,
            args.evaluation_manifest,
        )
    if args.action == "cohort-check":
        return cohort_audit(args.dataset, args.input, args.taxonomy, args.sites, args.classes)
    if args.action == "accrual":
        with args.taxonomy.open(encoding="utf-8") as stream:
            dictionary = taxonomy(stream, args.classes)
        return accrual(load_lesions(args.input, dictionary))
    if args.action == "case-review":
        return adjudication_report(args.input)
    if args.action == "readiness":
        return service_readiness(args.input)
    if args.action == "cutoffs":
        return calibration_grid_report(args.input, args.thresholds, rule.upper)
    if args.action == "screening":
        return screening_flow(args.input)
    if args.action == "baseline":
        return baseline_report(read_baseline(args.input))
    if args.action == "window":
        encounters = read_window(args.input)
        return window_report(encounters, rule, args.reference_review, max(args.period_ends), args.period_ends)
    if args.action == "readers":
        return Panel(read_panel(args.input)).analyse(rule)
    if args.action == "passages":
        return passage_report(read_passages(args.input))
    if args.action == "subtypes":
        return subtype_report(args.input)
    if args.action == "appendix":
        return theory_report(args.input)
    book = ScoreBook.read(args.input)
    if args.action == "paired":
        report = paired_report(book, args.variant, args.against, args.sites, args.replicates, args.seed)
        if args.sites is None:
            report["morphology"] = morphology_contrast(book, args.variant, args.against)
        return report
    rows = book.cohort(args.variant, args.sites)
    if args.action == "transport":
        return period_contrast(rows, tuple(args.periods), args.replicates, args.seed)
    if args.action == "subgroups":
        return subgroup_report(rows)
    if args.action == "scores":
        return operating_report(rows, rule, args.replicates, args.seed)
    raise ValueError("Unrecognised research task")


def main(arguments: list[str] | None = None) -> None:
    args = argument_parser().parse_args(arguments)
    if args.action == "rounds":
        run_training(build_federation(args), args.output, args.resume)
    elif args.action == "site-rounds":
        settings, inputs = model_inputs(args)
        rank_training(settings, inputs, args.device, args.output, args.restart_round)
    else:
        result = analyse(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, result)
    logging.getLogger(__name__).info("Completed %s", args.action)


if __name__ == "__main__":
    main()
