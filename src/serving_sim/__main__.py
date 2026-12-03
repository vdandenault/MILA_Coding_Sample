import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from serving_sim.allocation_experiment import forecast_error, loading_gpu_seconds, score_allocation
from serving_sim.azure import AZURE_FILES, read_azure
from serving_sim.experiments import (
    AZURE_RAW_DIR,
    SCHEDULERS,
    SPLITS,
    azure_split,
    fit_predictor,
    load_experiment_config,
    metrics_json,
    scheduler_for,
    score_scheduler,
    toy_predictor,
    validate_windows,
)
from serving_sim.logging_config import configure_logging
from serving_sim.metrics import summarize
from serving_sim.predictor import calibration
from serving_sim.scenarios import SCENARIOS, periodic_allocator, scenario_for
from serving_sim.simulator import simulate


def _write_report(report: dict) -> None:
    """Write a machine-readable report or JSONL record to stdout."""
    sys.stdout.write(json.dumps(report, separators=(",", ":")) + "\n")


def _replay(args: argparse.Namespace) -> None:
    for record in read_azure(
        args.raw_dir / AZURE_FILES[args.trace],
        trace_id=args.trace,
        model_id=args.model_id,
        deadline_budget_us=args.deadline_budget_us,
        start_us=args.start_us,
        duration_us=args.duration_us,
    ):
        _write_report(asdict(record))


def _run(args: argparse.Namespace) -> None:
    scenario = scenario_for(args.scenario, args.seed)
    config = scenario.config
    allocator = scenario.allocator
    if args.allocator is not None and (args.scenario != "periodic" or args.fixed_placement):
        raise ValueError("--allocator selects the policy for the periodic scenario")
    if args.fixed_placement:
        config = replace(config, initial_models=tuple(config.models))
        allocator = None
    if args.zero_startup:
        config = replace(
            config,
            models={model: replace(profile, startup_us=0) for model, profile in config.models.items()},
        )
    if args.allocator == "forecast":
        allocator = periodic_allocator(config)
    predictor = None
    scheduler_options = {}
    if args.scheduler in ("deadline", "deadline-static"):
        if args.scenario in ("scheduling", "periodic"):
            predictor = toy_predictor()
            scheduler_options["max_wait_us"] = 10
        else:
            experiment = load_experiment_config()
            experiment.data.raw_dir = str(args.raw_dir)
            validate_windows(experiment)
            predictor = fit_predictor(experiment, azure_split(experiment, "train"))
            scheduler_options.update(
                risk_budget=experiment.scheduler.risk_budget, max_wait_us=experiment.scheduler.max_wait_us,
            )
    scheduler = scheduler_for(
        args.scheduler, predictor, explain=args.explain or args.scenario == "scheduling", **scheduler_options,
    )
    result = simulate(scenario.trace, config, scenario.window, allocator, scheduler)
    overall, per_model = summarize(result.requests, result.events, scenario.window)
    _write_report({
        "scenario": args.scenario,
        "scheduler": args.scheduler,
        "seed": args.seed,
        "window": asdict(scenario.window),
        "config": asdict(config),
        "allocator": {key: value for key, value in asdict(allocator).items() if key != "_history"}
        if allocator else None,
        "loading_gpu_seconds": loading_gpu_seconds(result, scenario.window),
        "forecast_error": forecast_error(result),
        "metrics": metrics_json(overall),
        "per_model": {model: metrics_json(metrics) for model, metrics in per_model.items()},
        "peak_kv_tokens": result.peak_kv_tokens,
        "requests": [asdict(request) for request in result.requests],
        "events": [asdict(event) for event in result.events],
    })


def _compare(args: argparse.Namespace) -> None:
    config = load_experiment_config(args.config)
    if args.raw_dir is not None:
        config.data.raw_dir = str(args.raw_dir)
    if args.risk_budget is not None:
        config.scheduler.risk_budget = args.risk_budget
    if args.max_wait_us is not None:
        config.scheduler.max_wait_us = args.max_wait_us
    if args.mixed_deadlines:
        config.data.mixed_deadlines = True
    validate_windows(config)
    traces = {split: azure_split(config, split) for split in SPLITS}
    predictor = fit_predictor(config, traces["train"])
    prefixes = tuple(config.predictor.calibration_prefixes)
    windows = OmegaConf.to_container(config.data.windows, resolve=True)
    _write_report({
        "sources": dict(config.data.sources),
        "deadline_budget_us": config.data.deadline_budget_us,
        "tight_deadline_budget_us": config.data.tight_deadline_budget_us if config.data.mixed_deadlines else None,
        "splits": {
            name: {**windows[name], "requests": len(records)} for name, records in traces.items()
        },
        "window": {"arrival_cutoff_us": windows["test"]["duration_us"], "drain_us": config.data.drain_us},
        "config": OmegaConf.to_container(config.simulation, resolve=True),
        "experiment_config": OmegaConf.to_container(config, resolve=True),
        "risk_budget": config.scheduler.risk_budget,
        "max_wait_us": config.scheduler.max_wait_us,
        "calibration": {
            "conditional": calibration(predictor, traces["validation"], prefixes=prefixes),
            "static": calibration(predictor, traces["validation"], conditional=False, prefixes=prefixes),
        },
        "results": {
            name: score_scheduler(config, predictor, traces["test"], "test", name) for name in SCHEDULERS
        },
    })


def _compare_allocation(args: argparse.Namespace) -> None:
    config = load_experiment_config(args.config)
    if args.raw_dir is not None:
        config.data.raw_dir = str(args.raw_dir)
    if args.reactive_config is not None:
        reactive = load_experiment_config(args.reactive_config)
        config.allocation.backlog_threshold = reactive.allocation.backlog_threshold
    validate_windows(config)
    training = azure_split(config, "train")
    trace = azure_split(config, args.split)
    predictor = fit_predictor(config, training)
    results = {
        f"{scheduler}/{allocator}": score_allocation(
            config, predictor, training, trace, args.split, scheduler, allocator, include_decisions=True
        )
        for scheduler in ("fifo", "deadline")
        for allocator in ("reactive", "forecast")
    }
    _write_report({
        "split": args.split,
        "train_requests": len(training),
        "requests": [asdict(record.request) for record in trace],
        "experiment_config": OmegaConf.to_container(config, resolve=True),
        "results": results,
    })


def main() -> None:
    """Parse command-line arguments and run the selected experiment command."""
    try:
        configure_logging()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if sys.argv[1:2] == ["sweep"]:
        os.execv(sys.executable, [sys.executable, "-m", "serving_sim.sweep", *sys.argv[2:]])

    parser = argparse.ArgumentParser(description="Run LLM serving experiments.")
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser("replay", help="Export a window from an Azure trace as JSONL")
    replay.add_argument("trace", choices=AZURE_FILES)
    replay.add_argument("--raw-dir", type=Path, default=AZURE_RAW_DIR)
    replay.add_argument("--model-id", required=True)
    replay.add_argument("--deadline-budget-us", type=int, required=True)
    replay.add_argument("--start-us", type=int, default=0)
    replay.add_argument("--duration-us", type=int, required=True)
    replay.set_defaults(run=_replay, parser=replay)

    run = commands.add_parser("run", help="Run a CPU simulation and emit JSON")
    run.add_argument("scenario", choices=SCENARIOS)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--zero-startup", action="store_true", help="Set all model startup times to zero")
    run.add_argument("--scheduler", choices=SCHEDULERS, default="fifo")
    run.add_argument("--allocator", choices=("reactive", "forecast"), help="Choose the periodic scenario allocator")
    run.add_argument("--fixed-placement", action="store_true", help="Use one ready replica per model")
    run.add_argument("--explain", action="store_true", help="Log deadline scheduler batch alternatives")
    run.add_argument("--raw-dir", type=Path, default=AZURE_RAW_DIR)
    run.set_defaults(run=_run, parser=run)

    compare = commands.add_parser("compare", help="Compare schedulers on held-out Azure traffic")
    compare.add_argument("--config", type=Path, help="Load an experiment YAML, such as a saved sweep configuration")
    compare.add_argument("--raw-dir", type=Path)
    compare.add_argument("--risk-budget", type=float)
    compare.add_argument("--max-wait-us", type=int)
    compare.add_argument("--mixed-deadlines", action="store_true", help="Give every fourth request a tighter deadline")
    compare.set_defaults(run=_compare, parser=compare)

    allocation = commands.add_parser("compare-allocation", help="Compare four scheduler and allocator pairings")
    allocation.add_argument("--config", type=Path, help="Load the selected forecast trial YAML")
    allocation.add_argument("--reactive-config", type=Path, help="Read the backlog threshold from a reactive trial")
    allocation.add_argument("--raw-dir", type=Path)
    allocation.add_argument("--split", choices=("validation", "test"), default="test")
    allocation.set_defaults(run=_compare_allocation, parser=allocation)

    commands.add_parser("sweep", help="Run Hydra validation trials with saved configs and metrics")
    args = parser.parse_args()
    try:
        logging.getLogger(__name__).debug("Running %s", args.command)
        args.run(args)
    except (OSError, OverflowError, ValueError, OmegaConfBaseException) as exc:
        args.parser.error(str(exc))


if __name__ == "__main__":
    main()
