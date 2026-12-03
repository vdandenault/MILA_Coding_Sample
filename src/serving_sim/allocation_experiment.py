from bisect import bisect_right
from dataclasses import asdict, replace
from statistics import mean

from omegaconf import DictConfig

from serving_sim.allocator import ReactiveAllocator
from serving_sim.experiments import (
    SchedulerName,
    metrics_json,
    scheduler_for,
    simulation_config,
)
from serving_sim.forecast import ForecastAllocator, ServiceEstimate
from serving_sim.metrics import summarize
from serving_sim.predictor import LengthPredictor
from serving_sim.scheduler import Scheduler
from serving_sim.schema import (
    AllocationTick,
    Completion,
    Rejection,
    ReplayRequest,
    ReplicaStateChange,
    RunWindow,
)
from serving_sim.simulator import SimulationConfig, SimulationResult, simulate


def allocation_config(config: DictConfig) -> SimulationConfig:
    """Use the allocation experiment's GPU placement and startup times."""
    setup = simulation_config(config)
    return replace(
        setup,
        models={model: replace(profile, startup_us=config.allocation.startup_us[model])
                for model, profile in setup.models.items()},
        initial_models=tuple(config.allocation.initial_models),
        min_ready_us=config.allocation.min_ready_us,
    )


def fit_service_estimates(
    training: tuple[ReplayRequest, ...], setup: SimulationConfig, window: RunWindow, scheduler: Scheduler
) -> dict[str, ServiceEstimate]:
    """Fit average service work from completed requests in a fixed-placement training rollout."""
    fixed = replace(setup, initial_models=tuple(setup.models))
    rollout = simulate(training, fixed, window, scheduler=scheduler)
    completed = {event.request_id for event in rollout.events if isinstance(event, Completion)}
    groups = {model: [] for model in setup.models}
    for record in training:
        if record.request.request_id in completed:
            groups[record.request.model_id].append(record)
    estimates = {}
    for model, profile in setup.models.items():
        samples = groups[model]
        if not samples:
            raise ValueError(f"training rollout completed no requests for {model}")
        estimates[model] = ServiceEstimate(
            profile.startup_us, profile.prefill_us_per_token, profile.decode_us_per_token,
            mean(record.request.prompt_tokens for record in samples),
            mean(record.output_tokens for record in samples),
            len(samples),
        )
    return estimates


def forecast_error(result: SimulationResult) -> dict[str, dict]:
    """Score each recorded forecast against later arrivals after the run."""
    arrivals: dict[str, list[int]] = {}
    for request in result.requests:
        arrivals.setdefault(request.model_id, []).append(request.arrival_us)
    errors: dict[str, list[float]] = {}
    for event in result.events:
        if not isinstance(event, AllocationTick) or event.forecast_end_us is None:
            continue
        if event.forecast_end_us <= event.time_us:
            continue
        for model, prediction in event.forecast_arrivals.items():
            times = arrivals.get(model, [])
            actual = bisect_right(times, event.forecast_end_us) - bisect_right(times, event.time_us)
            errors.setdefault(model, []).append(abs(prediction - actual))
    return {model: {"windows": len(values), "mae_arrivals": mean(values)} for model, values in errors.items()}


def loading_gpu_seconds(result: SimulationResult, window: RunWindow) -> float:
    """Integrate time GPUs spent warming, including loads still pending at run end."""
    warming = {}
    total = 0
    for event in result.events:
        if isinstance(event, ReplicaStateChange):
            if event.state == "warming":
                warming[event.gpu_id] = event.time_us
            elif event.previous_state == "warming":
                total += event.time_us - warming.pop(event.gpu_id)
    total += sum(window.end_us - start for start in warming.values())
    return total / 1_000_000


def score_allocation(
    config: DictConfig, predictor: LengthPredictor, training: tuple[ReplayRequest, ...],
    trace: tuple[ReplayRequest, ...], split: str, scheduler_name: SchedulerName,
    allocator_name: str, include_decisions: bool = False,
) -> dict:
    """Evaluate one pairing on a shared trace and report original request IDs."""
    setup = allocation_config(config)
    window = RunWindow(config.data.windows[split].duration_us, config.data.drain_us)
    scheduler = scheduler_for(scheduler_name, predictor, config.scheduler.risk_budget, config.scheduler.max_wait_us)
    services = {}
    if allocator_name == "forecast":
        train_window = RunWindow(config.data.windows.train.duration_us, config.data.drain_us)
        services = fit_service_estimates(training, setup, train_window, scheduler)
        allocator = ForecastAllocator(
            services, setup.control_interval_us, config.allocation.horizon_ticks,
            config.allocation.lookback_ticks, config.data.deadline_budget_us,
            config.allocation.max_miss_rate, config.allocation.mode, config.allocation.period_ticks,
        )
    elif allocator_name == "reactive":
        allocator = ReactiveAllocator(config.allocation.backlog_threshold)
    else:
        raise ValueError(f"unknown allocator: {allocator_name}")
    result = simulate(trace, setup, window, allocator, scheduler)
    overall, by_model = summarize(result.requests, result.events, window)
    report = {
        "overall": metrics_json(overall),
        "by_model": {model: metrics_json(metrics) for model, metrics in by_model.items()},
        "loading_gpu_seconds": loading_gpu_seconds(result, window),
        "forecast_error": forecast_error(result),
        "service_fit": {model: asdict(estimate) for model, estimate in services.items()},
    }
    if include_decisions:
        completions = {event.request_id: event.time_us for event in result.events if isinstance(event, Completion)}
        rejected = {event.request_id for event in result.events if isinstance(event, Rejection)}
        report["requests"] = {
            request.request_id: {
                "completion_us": completions.get(request.request_id),
                "deadline_missed": (
                    request.request_id not in completions
                    or completions[request.request_id] > request.deadline_us
                ),
                "rejected": request.request_id in rejected,
            }
            for request in result.requests
        }
        report["allocation_events"] = [
            asdict(event) for event in result.events if isinstance(event, (AllocationTick, ReplicaStateChange))
        ]
    return report
