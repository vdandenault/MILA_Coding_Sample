import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from serving_sim.azure import AZURE_FILES, read_azure
from serving_sim.metrics import Metrics, summarize
from serving_sim.scenarios import SCENARIOS, scenario_for
from serving_sim.simulator import simulate


def _replay(args: argparse.Namespace) -> None:
    for record in read_azure(
        args.raw_dir / AZURE_FILES[args.trace],
        trace_id=args.trace,
        model_id=args.model_id,
        deadline_budget_us=args.deadline_budget_us,
        start_us=args.start_us,
        duration_us=args.duration_us,
    ):
        print(json.dumps(asdict(record), separators=(",", ":")))


def _metrics_json(metrics: Metrics) -> dict:
    return {**asdict(metrics), "deadline_miss_rate": metrics.deadline_miss_rate}


def _run(args: argparse.Namespace) -> None:
    scenario = scenario_for(args.scenario, args.seed)
    config = scenario.config
    if args.zero_startup:
        config = replace(
            config,
            models={model: replace(profile, startup_us=0) for model, profile in config.models.items()},
        )
    result = simulate(scenario.trace, config, scenario.window, scenario.allocator)
    overall, per_model = summarize(result.requests, result.events, scenario.window)
    print(json.dumps({
        "scenario": args.scenario,
        "seed": args.seed,
        "window": asdict(scenario.window),
        "config": asdict(config),
        "allocator": asdict(scenario.allocator) if scenario.allocator else None,
        "metrics": _metrics_json(overall),
        "per_model": {model: _metrics_json(metrics) for model, metrics in per_model.items()},
        "peak_kv_tokens": result.peak_kv_tokens,
        "requests": [asdict(request) for request in result.requests],
        "events": [asdict(event) for event in result.events],
    }, separators=(",", ":")))


def main() -> None:
    """Parse command-line arguments and run the selected experiment command."""
    parser = argparse.ArgumentParser(description="Run LLM serving experiments.")
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser("replay", help="Export a window from an Azure trace as JSONL")
    replay.add_argument("trace", choices=AZURE_FILES)
    replay.add_argument("--raw-dir", type=Path, default=Path("data/raw/azure-llm-2024"))
    replay.add_argument("--model-id", required=True)
    replay.add_argument("--deadline-budget-us", type=int, required=True)
    replay.add_argument("--start-us", type=int, default=0)
    replay.add_argument("--duration-us", type=int, required=True)
    replay.set_defaults(run=_replay, parser=replay)

    run = commands.add_parser("run", help="Run a CPU simulation and emit JSON")
    run.add_argument("scenario", choices=SCENARIOS)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--zero-startup", action="store_true", help="Set all model startup times to zero")
    run.set_defaults(run=_run, parser=run)

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, OverflowError, ValueError) as exc:
        args.parser.error(str(exc))


if __name__ == "__main__":
    main()
