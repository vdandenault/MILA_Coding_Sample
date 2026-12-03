from dataclasses import dataclass, field
from heapq import heapify, heapreplace
from typing import Literal

from serving_sim.allocator import (
    AllocationAction,
    AllocationObservation,
    AllocationPlan,
    ReplicaObservation,
    RetireReplica,
    StartReplica,
    action_fields,
)
from serving_sim.schema import AllocationEstimate

ForecastMode = Literal["recent", "seasonal"]


@dataclass(frozen=True)
class ServiceEstimate:
    startup_us: int
    prefill_us_per_token: int
    decode_us_per_token: int
    mean_prompt_tokens: float
    mean_output_tokens: float
    samples: int

    def service_us(self, prompt_tokens: float, generated: int = 0) -> float:
        return max(1, prompt_tokens * self.prefill_us_per_token
                   + max(1, self.mean_output_tokens - generated) * self.decode_us_per_token)


@dataclass
class ForecastAllocator:
    services: dict[str, ServiceEstimate]
    control_interval_us: int
    horizon_ticks: int
    lookback_ticks: int
    forecast_deadline_us: int
    max_miss_rate: float = 0.05
    mode: ForecastMode = "recent"
    period_ticks: int = 0
    _history: dict[str, list[int]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.services or min(
            self.control_interval_us, self.horizon_ticks, self.lookback_ticks, self.forecast_deadline_us
        ) <= 0:
            raise ValueError("forecast horizons, rate windows, and deadline budget must be positive")
        if self.horizon_ticks * self.control_interval_us < max(s.startup_us for s in self.services.values()):
            raise ValueError("planning horizon must cover the longest model startup")
        if not 0 <= self.max_miss_rate <= 1 or self.mode not in ("recent", "seasonal"):
            raise ValueError("invalid miss target or forecast mode")
        if self.mode == "seasonal" and self.period_ticks <= 0:
            raise ValueError("seasonal forecasting needs a positive period")
        self._history = {model: [] for model in self.services}

    def choose(self, observation: AllocationObservation) -> AllocationPlan:
        """Forecast from observed arrivals and choose one action, then replan next tick."""
        now = observation.now_us
        if now == 0:
            for counts in self._history.values():
                counts.clear()
        else:
            for model, counts in self._history.items():
                counts.append(observation.arrivals_since_tick.get(model, 0))
        end = now + self.horizon_ticks * self.control_interval_us
        if observation.arrival_cutoff_us is not None:
            end = min(end, observation.arrival_cutoff_us - 1)
        steps = max(0, (end - now) // self.control_interval_us)
        horizon_end = now + steps * self.control_interval_us

        totals = {}
        jobs = {}
        for model, service in self.services.items():
            waiting = observation.waiting.get(model, ())
            jobs[model] = [
                (now, request.deadline_us, service.service_us(request.prompt_tokens))
                for request in waiting
            ]
            forecasts = self._forecast(model, steps)
            totals[model] = sum(forecasts)
            cumulative = 0.0
            for step, rate in enumerate(forecasts, start=1):
                count = int(cumulative + rate + 0.5) - int(cumulative + 0.5)
                cumulative += rate
                arrival = now + step * self.control_interval_us
                jobs[model].extend(
                    (arrival, arrival + self.forecast_deadline_us, service.service_us(service.mean_prompt_tokens))
                    for _ in range(count)
                )

        actions: list[AllocationAction | None] = [None]
        for replica in observation.replicas:
            if replica.state == "free":
                actions.extend(StartReplica(replica.gpu_id, model) for model, queue in jobs.items() if queue)
            elif replica.can_retire:
                actions.append(RetireReplica(replica.gpu_id))
                actions.extend(
                    RetireReplica(replica.gpu_id, model) for model, queue in jobs.items()
                    if model != replica.model_id and queue
                )
        estimates = tuple(self._score(observation, action, jobs) for action in actions)
        best = min(range(len(estimates)), key=lambda index: self._rank(estimates[index]))
        return AllocationPlan(actions[best], totals, horizon_end, estimates)

    def _forecast(self, model: str, steps: int) -> list[float]:
        counts = self._history[model]
        recent = counts[-self.lookback_ticks:]
        rate = sum(recent) / len(recent) if recent else 0.0
        predictions = []
        for step in range(1, steps + 1):
            index = len(counts) + step - self.period_ticks - 1
            predictions.append(counts[index] if self.mode == "seasonal" and 0 <= index < len(counts) else rate)
        return predictions

    def _available_after_work(self, replica: ReplicaObservation, now: int) -> float:
        if replica.model_id is None:
            return now
        service = self.services[replica.model_id]
        work = sum(service.service_us(item.prompt_left, item.generated) for item in replica.active)
        return max(now + work, replica.busy_until_us)

    def _score(
        self, observation: AllocationObservation, action: AllocationAction | None,
        jobs: dict[str, list[tuple[int, int, float]]],
    ) -> AllocationEstimate:
        kind, gpu_id, model_id = action_fields(action)
        now = observation.now_us
        available: dict[str, list[float]] = {model: [] for model in self.services}
        loading = 0
        for replica in observation.replicas:
            release = self._available_after_work(replica, now)
            if replica.gpu_id == gpu_id:
                if model_id is not None:
                    startup = self.services[model_id].startup_us
                    available[model_id].append(release + startup)
                    loading += startup
            elif replica.state == "ready" and replica.model_id is not None:
                available[replica.model_id].append(release)
            elif replica.state == "warming" and replica.model_id is not None:
                available[replica.model_id].append(replica.ready_at_us)
                loading += max(0, replica.ready_at_us - now)
            elif replica.replacement_model is not None:
                model = replica.replacement_model
                startup = self.services[model].startup_us
                available[model].append(release + startup)
                loading += startup

        unserved = 0
        missed = {}
        counts = {model: len(queue) for model, queue in jobs.items()}
        for model, queue in jobs.items():
            gpu_times = available[model]
            if not gpu_times:
                missed[model] = len(queue)
                unserved += len(queue)
                continue
            heapify(gpu_times)
            missed[model] = 0
            for arrival, deadline, work in queue:
                finish = max(arrival, gpu_times[0]) + work
                missed[model] += finish > deadline
                heapreplace(gpu_times, finish)

        violation = sum(
            max(0, missed[model] / size - self.max_miss_rate) for model, size in counts.items() if size
        )
        return AllocationEstimate(kind, gpu_id, model_id, missed, counts, violation, unserved, loading)

    @staticmethod
    def _rank(estimate: AllocationEstimate) -> tuple[float, int, int, int]:
        return (
            estimate.excess_miss_rate, estimate.predicted_unserved,
            estimate.loading_gpu_us, sum(estimate.predicted_misses.values()),
        )
