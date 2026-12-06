"""Fit simulator timings and compare them with held-out vLLM request groups."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from math import ceil
from pathlib import Path
from statistics import median

from omegaconf import OmegaConf

from serving_sim.allocation_experiment import score_allocation
from serving_sim.allocator import ReactiveAllocator
from serving_sim.benchmark import load_config, read_kv_capacity
from serving_sim.experiments import (
    azure_split,
    fit_predictor,
    load_experiment_config,
    validate_windows,
)
from serving_sim.schema import (
    BatchStep,
    Completion,
    ReplayRequest,
    ReplicaStateChange,
    Request,
    RunWindow,
)
from serving_sim.simulator import ModelProfile, SimulationConfig, simulate

US_PER_S = 1_000_000


def measurements(directory: Path) -> list[dict]:
    config = load_config(directory / "config.yaml", None)
    with (directory / "measurements.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    for trial, model in enumerate(config.sequence, start=1):
        trial_rows = [row for row in rows if row["trial"] == trial and row["model"] == model]
        events = Counter(row["event"] for row in trial_rows)
        if events["ready"] != 1 or events["released"] != 1:
            raise ValueError(f"{directory}: incomplete launch {trial}")
        actual = Counter(
            (row["prompt_tokens"], row["output_tokens"], row.get("concurrency", 1))
            for row in trial_rows if row["event"] in ("request", "group") and not row["warmup"]
        )
        expected = {
            (prompt, output, concurrency): config.repeats
            for prompt in config.prompt_tokens for output in config.output_tokens
            for concurrency in config.concurrency
        }
        if actual != expected:
            raise ValueError(f"{directory}: incomplete measurement grid for launch {trial}")
    return rows


def fit_profiles(
    sweep: Path, startup_runs: list[Path], rows: list[dict],
) -> tuple[dict[str, ModelProfile], dict[str, list[int]]]:
    config = load_config(sweep / "config.yaml", None)
    starts = {model: [] for model in dict.fromkeys(config.sequence)}
    for directory in [sweep, *startup_runs]:
        run_rows = rows if directory == sweep else measurements(directory)
        for row in run_rows:
            if row["event"] == "ready" and row["model"] in starts:
                starts[row["model"]].append(round(US_PER_S * row["startup_s"]))
    profiles = {}
    for model, times in starts.items():
        serial = [
            row for row in rows if row["event"] == "request" and row["model"] == model and not row["warmup"]
        ]
        decode = [row["decode_s_per_token"] for row in serial if row["decode_s_per_token"] is not None]
        if not serial or not decode:
            raise ValueError(f"{model}: need serial timings including multi-token decodes")
        prefill = sum(row["prompt_tokens"] * row["prefill_s"] for row in serial) / sum(
            row["prompt_tokens"] ** 2 for row in serial
        )
        capacities = []
        for row in rows:
            if row["event"] == "ready" and row["model"] == model:
                trial = row["trial"]
                capacity = row.get("kv_capacity_tokens")
                if capacity is None:
                    log = sweep / f"vllm-{trial:02d}.log"
                    capacity = read_kv_capacity(log) if log.is_file() else None
                if capacity is None:
                    raise ValueError(f"{model}: missing vLLM KV capacity in launch {trial}")
                capacities.append(capacity)
        capacity = min(capacities)
        if max(config.concurrency) * config.context_limit > capacity:
            raise ValueError(f"{model}: sweep can exceed measured KV capacity")
        profiles[model] = ModelProfile(
            startup_us=round(median(times)), prefill_us_per_token=max(1, round(US_PER_S * prefill)),
            decode_us_per_token=max(1, round(US_PER_S * median(decode))),
            kv_capacity_tokens=capacity, max_output_tokens=max(config.output_tokens),
        )
        profiles[model] = fit_decode_batch_cost(
            profiles[model], model, rows, config.context_limit,
        )
    return profiles, starts


def group_trace(row: dict, arrival_us: int = 0, prefix: str = "request") -> tuple[ReplayRequest, ...]:
    return tuple(
        ReplayRequest(
            Request(f"{prefix}-{index}", row["model"], arrival_us, row["prompt_tokens"], arrival_us + 120 * US_PER_S),
            row["output_tokens"],
        )
        for index in range(row.get("concurrency", 1))
    )


def fit_decode_batch_cost(
    profile: ModelProfile, model: str, rows: list[dict], context_limit: int,
) -> ModelProfile:
    """Keep the serial cost fixed and fit the work added by extra decoders."""
    groups = {}
    for row in rows:
        if row["event"] == "group" and row["model"] == model and not row["warmup"]:
            key = row["prompt_tokens"], row["output_tokens"], row["concurrency"]
            groups.setdefault(key, []).append(row)
    if not groups:
        return profile

    setup = SimulationConfig({model: replace(profile, decode_us_per_extra_token=0)}, (model,), context_limit, 100_000)
    weighted_residual = extra_work_squared = 0
    for samples in groups.values():
        result = simulate(group_trace(samples[0]), setup, RunWindow(1, 120 * US_PER_S))
        completions = [event.time_us for event in result.events if isinstance(event, Completion)]
        if len(completions) != samples[0]["concurrency"]:
            raise ValueError(f"{model}: incomplete simulated calibration group")
        extra_work = sum(
            max(0, len(event.decode_request_ids) - 1) for event in result.events if isinstance(event, BatchStep)
        )
        measured_us = US_PER_S * median(row["group_client_s"] for row in samples)
        weighted_residual += extra_work * (measured_us - max(completions))
        extra_work_squared += extra_work ** 2
    if not extra_work_squared:
        raise ValueError(f"{model}: calibration groups did not exercise batched decode")
    return replace(profile, decode_us_per_extra_token=max(0, round(weighted_residual / extra_work_squared)))


def compare_replays(
    rows: list[dict], profiles: dict[str, ModelProfile], context_limit: int,
) -> tuple[list[dict], list[dict]]:
    groups = {}
    for row in rows:
        if row["event"] in ("request", "group") and not row["warmup"]:
            key = row["model"], row["prompt_tokens"], row["output_tokens"], row.get("concurrency", 1)
            groups.setdefault(key, []).append(row)
    if not groups:
        raise ValueError("holdout has no request measurements")
    holdout_output_cap = max(key[2] for key in groups)
    models = {
        model: replace(profile, max_output_tokens=max(profile.max_output_tokens, holdout_output_cap))
        for model, profile in profiles.items()
    }
    by_group = []
    tick = 100_000
    for (model, prompt, output, concurrency), samples in sorted(groups.items()):
        setup = SimulationConfig(models, (model,), context_limit, tick)
        result = simulate(group_trace(samples[0]), setup, RunWindow(1, 120 * US_PER_S))
        completions = [event.time_us for event in result.events if isinstance(event, Completion)]
        if len(completions) != concurrency:
            raise ValueError(f"{model}: incomplete simulated group at concurrency {concurrency}")
        measured = median(
            row["group_client_s"] if row["event"] == "group" else row["client_e2e_s"] for row in samples
        )
        predicted = max(completions) / US_PER_S
        batches = Counter(
            len(event.decode_request_ids) for event in result.events
            if isinstance(event, BatchStep) and event.decode_request_ids
        )
        by_group.append({
            "model": model, "prompt_tokens": prompt, "output_tokens": output,
            "offered_concurrency": concurrency, "simulated_decode_iterations_by_batch_size": dict(batches),
            "live_group_completion_s": measured, "simulated_group_completion_s": predicted,
            "error_s": predicted - measured, "relative_error": (predicted - measured) / measured,
        })

    swaps = []
    for row in rows:
        if row["event"] != "ready" or row["swap_to_ready_s"] is None:
            continue
        previous, model = row["previous_model"], row["model"]
        source = next(sample for sample in groups.values() if sample[0]["model"] == previous)[0]
        target = next(sample for sample in groups.values() if sample[0]["model"] == model)[0]
        first_trace = group_trace(source, prefix="before")
        setup = SimulationConfig(models, (previous,), context_limit, tick)
        first_run = simulate(first_trace, setup, RunWindow(1, 120 * US_PER_S))
        finished = max(event.time_us for event in first_run.events if isinstance(event, Completion))
        swap_at = (finished // tick + 1) * tick
        trace = (*first_trace, *group_trace(target, swap_at, "after"))
        result = simulate(trace, setup, RunWindow(swap_at + 1, 120 * US_PER_S), ReactiveAllocator())
        ready = next(
            event.time_us for event in result.events
            if isinstance(event, ReplicaStateChange) and event.model_id == model and event.state == "ready"
        )
        predicted = (ready - swap_at) / US_PER_S
        swaps.append({
            "from": previous, "to": model, "live_swap_to_ready_s": row["swap_to_ready_s"],
            "simulated_swap_to_ready_s": predicted, "error_s": predicted - row["swap_to_ready_s"],
        })
    return by_group, swaps


def allocator_sensitivity(
    raw_dir: Path, profiles: dict[str, ModelProfile], starts: dict[str, list[int]], context_limit: int,
    *, extended: bool = False,
) -> dict:
    config = load_experiment_config()
    config.data.raw_dir = str(raw_dir)
    config.allocation.backlog_threshold = 2
    config.allocation.horizon_ticks = 10
    config.allocation.lookback_ticks = 5
    if extended:
        config.data.windows.test.start_us = 90 * US_PER_S
        config.data.windows.test.duration_us = 60 * US_PER_S
    validate_windows(config)
    train = azure_split(config, "train")
    test = azure_split(config, "test")
    beyond_context = dict(Counter(
        row.request.model_id for row in test if row.request.prompt_tokens + row.output_tokens > context_limit
    ))
    if extended:
        train = tuple(row for row in train if row.request.prompt_tokens + row.output_tokens <= context_limit)
        test = tuple(row for row in test if row.request.prompt_tokens + row.output_tokens <= context_limit)
    predictor = fit_predictor(config, train)
    baseline = dict(config.allocation.startup_us)
    measured = {
        "observed_min": {model: min(samples) for model, samples in starts.items()},
        "observed_median": {model: profile.startup_us for model, profile in profiles.items()},
        "observed_max": {model: max(samples) for model, samples in starts.items()},
    }
    horizon = max(
        config.allocation.horizon_ticks,
        ceil(max(measured["observed_max"].values()) / config.simulation.control_interval_us),
    )
    cases = {}
    settings = measured if extended else {
        "step4_baseline": baseline, "calibrated_service_reference_startup": baseline, **measured,
    }
    for label, startups in settings.items():
        config.allocation.startup_us = startups
        if label != "step4_baseline":
            config.allocation.horizon_ticks = horizon if label in measured else 10
            for model, profile in profiles.items():
                # Keep the original trace admission assumptions across Azure cases.
                config.simulation.models[model].prefill_us_per_token = profile.prefill_us_per_token
                config.simulation.models[model].decode_us_per_token = profile.decode_us_per_token
                config.simulation.models[model].decode_us_per_extra_token = profile.decode_us_per_extra_token
        cases[label] = {
            "config": OmegaConf.to_container(config, resolve=True),
            "results": {
                f"{scheduler}/{allocator}": score_allocation(
                    config, predictor, train, test, "test", scheduler, allocator,
                )
                for scheduler in ("fifo", "deadline") for allocator in ("reactive", "forecast")
            },
        }
    return {
        "train_requests": len(train), "test_requests": len(test), "calibration_context_limit": context_limit,
        "test_requests_beyond_calibration_context": beyond_context,
        "out_of_context_requests_excluded": extended,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--startup-run", type=Path, action="append", default=[])
    parser.add_argument("--azure-dir", type=Path)
    parser.add_argument("--extended-azure", action="store_true", help="Replay in-context requests from Azure seconds 90–150")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.extended_azure and not args.azure_dir:
        parser.error("--extended-azure requires --azure-dir")
    directories = [args.sweep, args.holdout, *args.startup_run]
    if len({path.resolve() for path in directories}) != len(directories):
        parser.error("use distinct sweep, holdout, and startup run directories")
    sweep = measurements(args.sweep)
    holdout = measurements(args.holdout)
    sweep_lengths = {(row["prompt_tokens"], row["output_tokens"]) for row in sweep if row["event"] == "request"}
    if any((row["prompt_tokens"], row["output_tokens"]) in sweep_lengths
           for row in holdout if row["event"] in ("request", "group")):
        parser.error("holdout token-length pairs must be separate from the sweep")
    profiles, starts = fit_profiles(args.sweep, args.startup_run, sweep)
    config = load_config(args.holdout / "config.yaml", None)
    groups, swaps = compare_replays(holdout, profiles, config.context_limit)
    linear_profiles = {model: replace(profile, decode_us_per_extra_token=None) for model, profile in profiles.items()}
    linear_groups, _ = compare_replays(holdout, linear_profiles, config.context_limit)
    report = {
        "sweep": str(args.sweep), "startup_runs": [str(path) for path in args.startup_run],
        "holdout": str(args.holdout), "profiles": {model: asdict(profile) for model, profile in profiles.items()},
        "fit": {
            "prefill": "Through-origin least squares on serial request prefill time and prompt tokens",
            "decode": "Median serial engine decode time per token after the first token",
            "batch_decode": "Nonnegative marginal cost fitted to calibration group completion times",
            "startup": "Median measured time from worker process launch to readiness",
            "holdout": "Client group completion compared with simultaneous-arrival FIFO simulation",
        },
        "startup_samples_us": starts, "holdout_groups": groups, "linear_baseline_holdout_groups": linear_groups,
        "holdout_swaps": swaps,
    }
    if args.azure_dir:
        report["allocator_sensitivity"] = allocator_sensitivity(
            args.azure_dir, profiles, starts, load_config(args.sweep / "config.yaml", None).context_limit,
            extended=args.extended_azure,
        )
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
