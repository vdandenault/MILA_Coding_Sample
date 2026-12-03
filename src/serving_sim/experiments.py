from collections.abc import Iterable
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path
from typing import Literal, get_args

from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf

from serving_sim.azure import AZURE_FILES, read_azure
from serving_sim.metrics import Metrics, summarize
from serving_sim.predictor import LengthPredictor
from serving_sim.scheduler import DeadlineScheduler, FixedChunkScheduler, Scheduler
from serving_sim.schema import ReplayRequest, Request, RunWindow
from serving_sim.simulator import (
    ModelProfile,
    SimulationConfig,
    SimulationResult,
    simulate,
)

SchedulerName = Literal["fifo", "edf", "deadline", "deadline-static"]
SCHEDULERS = get_args(SchedulerName)

AZURE_RAW_DIR = Path("data/raw/azure-llm-2024")
SPLITS = ("train", "validation", "test")


def load_experiment_config(path: Path | None = None) -> DictConfig:
    """Load the packaged Hydra defaults or merge a saved YAML config over them."""
    with initialize_config_module(config_module="serving_sim.configs", version_base="1.3"):
        config = compose(config_name="azure")
    if path is not None:
        config = OmegaConf.merge(config, OmegaConf.load(path))
    return config


def validate_windows(config: DictConfig) -> None:
    """Check that training, validation, and test windows are separate and ordered."""
    previous_end = 0
    for split in SPLITS:
        window = config.data.windows[split]
        if window.start_us < previous_end or window.duration_us <= 0:
            raise ValueError(f"invalid or overlapping {split} window")
        previous_end = window.start_us + window.duration_us


def azure_split(config: DictConfig, split: str) -> tuple[ReplayRequest, ...]:
    """Load one chronological split from both sources on a shared replay clock."""
    window = config.data.windows[split]
    directory = Path(config.data.raw_dir)
    trace = (
        record
        for source, model in config.data.sources.items()
        for record in read_azure(
            directory / AZURE_FILES[source], trace_id=source, model_id=model,
            deadline_budget_us=config.data.deadline_budget_us,
            duration_us=window.duration_us, start_us=window.start_us,
        )
    )
    ordered = tuple(sorted(trace, key=lambda record: record.request.arrival_us))
    if not ordered:
        raise ValueError(f"Azure {split} window has no requests")
    if split != "train" and config.data.mixed_deadlines:
        return mixed_deadlines(ordered, config.data.tight_deadline_every, config.data.tight_deadline_budget_us)
    return ordered


def fit_predictor(config: DictConfig, training: Iterable[ReplayRequest]) -> LengthPredictor:
    """Fit from the configured training window and length features."""
    return LengthPredictor.fit(
        training, tuple(config.predictor.prompt_boundaries), config.predictor.min_bucket_samples
    )


def scheduler_for(
    name: SchedulerName, predictor: LengthPredictor | None = None,
    risk_budget: float = 0.1, max_wait_us: int = 1_000_000, explain: bool = False,
) -> Scheduler:
    """Build a scheduler with shared batching parameters for an experiment."""
    if name in ("fifo", "edf"):
        return FixedChunkScheduler(earliest_deadline_first=name == "edf")
    if name not in ("deadline", "deadline-static"):
        raise ValueError(f"unknown scheduler: {name}")
    if predictor is None:
        raise ValueError("deadline scheduling needs a fitted predictor")
    return DeadlineScheduler(predictor, risk_budget, max_wait_us, name == "deadline", explain)


def mixed_deadlines(
    trace: Iterable[ReplayRequest], every: int, budget_us: int
) -> tuple[ReplayRequest, ...]:
    """Assign shorter deadlines periodically using arrival order alone."""
    if every <= 0 or budget_us <= 0:
        raise ValueError("mixed deadlines need a positive interval and budget")
    result = []
    for index, record in enumerate(trace):
        if index % every == 0:
            request = record.request
            record = replace(
                record, request=replace(request, deadline_us=request.arrival_us + budget_us)
            )
        result.append(record)
    return tuple(result)


def toy_predictor() -> LengthPredictor:
    """Fit on separate one-token examples for the hand-checkable trace."""
    return LengthPredictor.fit(
        ReplayRequest(Request(f"training-{index}", "small", 0, index, 1), 1)
        for index in range(1, 9)
    )


def metrics_by_length(
    result: SimulationResult, trace: Iterable[ReplayRequest], window: RunWindow,
    boundaries: tuple[int, ...],
) -> dict[str, Metrics]:
    """Report outcomes by realized output length for retrospective analysis."""
    if tuple(sorted(set(boundaries))) != boundaries or any(bound < 0 for bound in boundaries):
        raise ValueError("report boundaries must increase and be nonnegative")
    limits = (0, *(limit + 1 for limit in boundaries))
    labels = [f"{low}–{high - 1}" for low, high in pairwise(limits)]
    labels.append(f"{limits[-1]}+")
    groups: dict[str, list[Request]] = {label: [] for label in labels}
    for record in trace:
        index = sum(record.output_tokens > boundary for boundary in boundaries)
        groups[labels[index]].append(record.request)
    return {
        group: summarize(requests, result.events, window)[0]
        for group, requests in groups.items()
    }


def metrics_json(metrics: Metrics) -> dict:
    return {**asdict(metrics), "deadline_miss_rate": metrics.deadline_miss_rate}


def score_scheduler(
    config: DictConfig, predictor: LengthPredictor, trace: tuple[ReplayRequest, ...],
    split: str, name: SchedulerName,
) -> dict:
    """Evaluate one scheduler with the placement and window held fixed."""
    window = RunWindow(config.data.windows[split].duration_us, config.data.drain_us)
    scheduler = scheduler_for(name, predictor, config.scheduler.risk_budget, config.scheduler.max_wait_us)
    result = simulate(trace, simulation_config(config), window, scheduler=scheduler)
    overall, by_model = summarize(result.requests, result.events, window)
    by_length = metrics_by_length(result, trace, window, tuple(config.report.output_length_boundaries))
    return {
        "overall": metrics_json(overall),
        "by_model": {model: metrics_json(metrics) for model, metrics in by_model.items()},
        "by_output_length": {group: metrics_json(metrics) for group, metrics in by_length.items()},
        "peak_kv_tokens": result.peak_kv_tokens,
    }


def simulation_config(config: DictConfig) -> SimulationConfig:
    """Convert the experiment YAML into simulator profiles."""
    simulation = OmegaConf.to_container(config.simulation, resolve=True)
    simulation["models"] = {model: ModelProfile(**profile) for model, profile in simulation["models"].items()}
    simulation["initial_models"] = tuple(simulation["initial_models"])
    return SimulationConfig(**simulation)
