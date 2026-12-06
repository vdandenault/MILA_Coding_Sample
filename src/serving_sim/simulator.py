from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import IntEnum
from functools import partial
from heapq import heappop, heappush
from itertools import count

from serving_sim.allocator import (
    AllocationObservation,
    AllocationPlan,
    Allocator,
    ReplicaObservation,
    RetireReplica,
    StartReplica,
    action_fields,
)
from serving_sim.scheduler import (
    BatchChoice,
    BatchObservation,
    FixedChunkScheduler,
    Progress,
    Scheduler,
)
from serving_sim.schema import (
    AllocationTick,
    Arrival,
    BatchAlternative,
    BatchStep,
    Completion,
    Event,
    FirstToken,
    Rejection,
    ReplayRequest,
    ReplicaState,
    ReplicaStateChange,
    Request,
    RunWindow,
    ScheduleDecision,
)


@dataclass(frozen=True)
class ModelProfile:
    startup_us: int
    prefill_us_per_token: int
    decode_us_per_token: int
    kv_capacity_tokens: int
    max_output_tokens: int
    decode_us_per_extra_token: int | None = None

    def __post_init__(self) -> None:
        if min(self.prefill_us_per_token, self.decode_us_per_token, self.kv_capacity_tokens) <= 0:
            raise ValueError("token timings and KV capacity must be positive")
        if self.decode_us_per_extra_token is not None and self.decode_us_per_extra_token < 0:
            raise ValueError("marginal decode cost must be nonnegative")
        if self.startup_us < 0 or not 0 <= self.max_output_tokens <= self.kv_capacity_tokens:
            raise ValueError("startup must be nonnegative and the output cap must fit in KV")


@dataclass(frozen=True)
class SimulationConfig:
    models: dict[str, ModelProfile]
    initial_models: tuple[str | None, ...]
    prefill_chunk_tokens: int
    control_interval_us: int
    min_ready_us: int = 0

    def __post_init__(self) -> None:
        if not self.models or not all(self.models) or not self.initial_models:
            raise ValueError("configure at least one named model and one GPU")
        if any(model not in self.models for model in self.initial_models if model is not None):
            raise ValueError("initial placements must reference configured models")
        if min(self.prefill_chunk_tokens, self.control_interval_us) <= 0 or self.min_ready_us < 0:
            raise ValueError("chunk and tick must be positive and minimum ready time nonnegative")


@dataclass(frozen=True)
class SimulationResult:
    requests: tuple[Request, ...]
    events: tuple[Event, ...]
    peak_kv_tokens: dict[str, int]


@dataclass
class _ActiveRequest:
    record: ReplayRequest
    reserved_tokens: int
    prefilled: int = 0
    generated: int = 0


@dataclass
class _Replica:
    gpu_id: str
    model_id: str | None
    state: ReplicaState
    ready_since_us: int = 0
    replacement_model: str | None = None
    busy: bool = False
    ready_at_us: int = 0
    busy_until_us: int = 0
    active: dict[str, _ActiveRequest] = field(default_factory=dict)
    kv_tokens: int = 0
    peak_kv_tokens: int = 0


class _Priority(IntEnum):
    BATCH = 0
    READY = 1
    ARRIVAL = 2
    CONTROL = 3


def simulate(
    trace: Iterable[ReplayRequest],
    config: SimulationConfig,
    window: RunWindow,
    allocator: Allocator | None = None,
    scheduler: Scheduler | None = None,
) -> SimulationResult:
    """Run one trace with fixed placement or a replica allocator."""
    return _Simulation(config, window, allocator, scheduler or FixedChunkScheduler()).run(trace)


class _Simulation:
    def __init__(
        self, config: SimulationConfig, window: RunWindow, allocator: Allocator | None, scheduler: Scheduler
    ):
        self.config = config
        self.profiles = dict(config.models)
        self.window = window
        self.allocator = allocator
        self.scheduler = scheduler
        self.now = 0
        self.events: list[Event] = []
        self.pending: list[tuple[int, _Priority, int, Callable[[], None]]] = []
        self.sequence = count()
        self.queues: dict[str, deque[ReplayRequest]] = {model: deque() for model in self.profiles}
        self.recent_arrivals = dict.fromkeys(self.profiles, 0)
        self.replicas = {
            f"gpu-{index}": _Replica(
                gpu_id=f"gpu-{index}", model_id=model, state="free" if model is None else "ready"
            )
            for index, model in enumerate(config.initial_models)
        }

    def run(self, trace: Iterable[ReplayRequest]) -> SimulationResult:
        requests: dict[str, Request] = {}
        for record in trace:
            request = record.request
            if request.arrival_us >= self.window.arrival_cutoff_us:
                continue
            if request.request_id in requests:
                raise ValueError(f"duplicate request ID: {request.request_id}")
            profile = self.profiles.get(request.model_id)
            if profile is None:
                raise ValueError(f"unknown model: {request.model_id}")
            if record.output_tokens > profile.max_output_tokens:
                raise ValueError(f"output length exceeds configured cap: {request.request_id}")
            requests[request.request_id] = request
            self._schedule(request.arrival_us, _Priority.ARRIVAL, partial(self._arrive, record))

        if self.allocator is not None:
            self._schedule(0, _Priority.CONTROL, self._control)

        while self.pending:
            self.now = self.pending[0][0]
            while self.pending and self.pending[0][0] == self.now:
                _, _, _, callback = heappop(self.pending)
                callback()
            if self.now < self.window.end_us:
                for replica in self.replicas.values():
                    self._dispatch(replica)

        return SimulationResult(
            requests=tuple(sorted(requests.values(), key=lambda request: request.arrival_us)),
            events=tuple(self.events),
            peak_kv_tokens={gpu: replica.peak_kv_tokens for gpu, replica in self.replicas.items()},
        )

    def _schedule(self, time_us: int, priority: _Priority, callback: Callable[[], None]) -> None:
        if time_us <= self.window.end_us:
            heappush(self.pending, (time_us, priority, next(self.sequence), callback))

    def _arrive(self, record: ReplayRequest) -> None:
        request = record.request
        self.events.append(Arrival(self.now, request.request_id))
        self.recent_arrivals[request.model_id] += 1
        profile = self.profiles[request.model_id]
        if request.prompt_tokens + profile.max_output_tokens > profile.kv_capacity_tokens:
            self.events.append(Rejection(self.now, request.request_id))
        else:
            self.queues[request.model_id].append(record)

    def _dispatch(self, replica: _Replica) -> None:
        model = replica.model_id
        if replica.busy or replica.state not in ("ready", "draining") or model is None:
            return

        profile = self.profiles[model]
        queue = self.queues[model] if replica.state == "ready" else ()
        while replica.active or queue:
            observation = BatchObservation(
                now_us=self.now,
                active=tuple(
                    Progress(item.record.request, item.prefilled, item.generated)
                    for item in replica.active.values()
                ),
                waiting=tuple(record.request for record in queue),
                kv_free_tokens=profile.kv_capacity_tokens - replica.kv_tokens,
                output_reserve_tokens=profile.max_output_tokens,
                chunk_tokens=self.config.prefill_chunk_tokens,
                prefill_us_per_token=profile.prefill_us_per_token,
                decode_us_per_token=profile.decode_us_per_token,
                decode_us_per_extra_token=profile.decode_us_per_extra_token,
            )
            choice = self.scheduler.choose(observation)
            plan = choice.plan
            if plan.admit is not None:
                record = next((row for row in queue if row.request.request_id == plan.admit), None)
                if record is None or not observation.fits(record.request) or any(
                    item.prompt_left for item in observation.active
                ):
                    raise ValueError(f"infeasible admission: {plan.admit}")
                self.queues[model].remove(record)
                if not record.request.prompt_tokens and not record.output_tokens:
                    self.events.append(Completion(self.now, plan.admit))
                    continue
                self._admit(replica, record, profile)

            if plan.prefill is not None:
                request_id, tokens = plan.prefill
                item = replica.active.get(request_id)
                if item is None or not 0 < tokens <= min(
                    item.record.request.prompt_tokens - item.prefilled, observation.chunk_tokens
                ):
                    raise ValueError(f"infeasible prefill: {plan.prefill}")
            if len(set(plan.decode)) != len(plan.decode) or any(
                request_id not in replica.active or
                replica.active[request_id].prefilled != replica.active[request_id].record.request.prompt_tokens
                for request_id in plan.decode
            ):
                raise ValueError(f"infeasible decode: {plan.decode}")
            duration = observation.duration(plan)
            if duration:
                self._log_choice(replica.gpu_id, choice)
                replica.busy = True
                replica.busy_until_us = self.now + duration
                self._schedule(
                    self.now + duration,
                    _Priority.BATCH,
                    partial(self._finish_batch, replica, model, (plan.prefill,) if plan.prefill else (), plan.decode),
                )
            elif replica.active:
                raise ValueError("scheduler must advance active requests")
            return

    def _admit(self, replica: _Replica, record: ReplayRequest, profile: ModelProfile) -> None:
        reserved = record.request.prompt_tokens + profile.max_output_tokens
        replica.active[record.request.request_id] = _ActiveRequest(record=record, reserved_tokens=reserved)
        replica.kv_tokens += reserved
        replica.peak_kv_tokens = max(replica.peak_kv_tokens, replica.kv_tokens)

    def _log_choice(self, gpu_id: str, choice: BatchChoice) -> None:
        if choice.scores:
            alternatives = tuple(
                BatchAlternative(
                    score.plan.admit, score.plan.prefill, score.plan.decode,
                    score.duration_us, score.max_miss_probability, score.violation,
                )
                for score in choice.scores
            )
            selected = next(index for index, score in enumerate(choice.scores) if score.plan == choice.plan)
            self.events.append(ScheduleDecision(self.now, gpu_id, selected, alternatives, choice.enforced_progress))

    def _finish_batch(
        self, replica: _Replica, model: str, prefill: tuple[tuple[str, int], ...], decode: tuple[str, ...]
    ) -> None:
        self.events.append(BatchStep(self.now, replica.gpu_id, model, prefill, decode))
        replica.busy = False
        for request_id, tokens in prefill:
            active = replica.active[request_id]
            active.prefilled += tokens
            if active.prefilled == active.record.request.prompt_tokens and not active.record.output_tokens:
                self._complete(replica, request_id)
        for request_id in decode:
            active = replica.active[request_id]
            active.generated += 1
            if active.generated == 1:
                self.events.append(FirstToken(self.now, request_id))
            if active.generated == active.record.output_tokens:
                self._complete(replica, request_id)
        if replica.state == "draining" and not replica.active:
            self._release(replica)

    def _complete(self, replica: _Replica, request_id: str) -> None:
        replica.kv_tokens -= replica.active.pop(request_id).reserved_tokens
        self.events.append(Completion(self.now, request_id))

    def _can_retire(self, replica: _Replica) -> bool:
        return replica.state == "ready" and self.now - replica.ready_since_us >= self.config.min_ready_us

    def _control(self) -> None:
        if self.allocator is None:
            return
        observation = AllocationObservation(
            backlog={model: len(queue) for model, queue in self.queues.items()},
            replicas=tuple(
                ReplicaObservation(
                    replica.gpu_id, replica.state, replica.model_id,
                    replica.replacement_model, self._can_retire(replica),
                    replica.ready_at_us, replica.busy_until_us,
                    tuple(Progress(item.record.request, item.prefilled, item.generated)
                          for item in replica.active.values()),
                )
                for replica in self.replicas.values()
            ),
            now_us=self.now,
            waiting={model: tuple(record.request for record in queue) for model, queue in self.queues.items()},
            arrivals_since_tick=self.recent_arrivals.copy(),
            arrival_cutoff_us=self.window.arrival_cutoff_us,
        )
        decision = self.allocator.choose(observation)
        plan = decision if isinstance(decision, AllocationPlan) else None
        action = plan.action if plan is not None else decision
        kind, gpu_id, model_id = action_fields(action)
        self.events.append(AllocationTick(
            self.now, kind, gpu_id, model_id, observation.backlog, observation.arrivals_since_tick,
            forecast_arrivals=plan.forecast_arrivals if plan else {},
            forecast_end_us=plan.forecast_end_us if plan else None,
            candidates=plan.candidates if plan else (),
        ))
        self.recent_arrivals = dict.fromkeys(self.profiles, 0)
        if isinstance(action, StartReplica):
            replica = self._action_replica(action.gpu_id)
            if replica.state != "free":
                raise ValueError(f"cannot start on occupied GPU: {replica.gpu_id}")
            self._start(replica, action.model_id)
        elif isinstance(action, RetireReplica):
            replica = self._action_replica(action.gpu_id)
            if not self._can_retire(replica):
                raise ValueError(f"replica cannot retire: {replica.gpu_id}")
            if action.replacement_model is not None and action.replacement_model not in self.profiles:
                raise ValueError(f"unknown replacement model: {action.replacement_model}")
            replica.replacement_model = action.replacement_model
            self._transition(replica, "draining")
            if not replica.active:
                self._release(replica)
        elif action is not None:
            raise ValueError(f"unknown allocator action: {action!r}")
        next_tick = self.now + self.config.control_interval_us
        if next_tick < self.window.end_us:
            self._schedule(next_tick, _Priority.CONTROL, self._control)

    def _action_replica(self, gpu_id: str) -> _Replica:
        if gpu_id not in self.replicas:
            raise ValueError(f"unknown GPU: {gpu_id}")
        return self.replicas[gpu_id]

    def _transition(self, replica: _Replica, state: ReplicaState) -> None:
        if replica.model_id is None:
            raise RuntimeError("replica state transition needs a model")
        self.events.append(
            ReplicaStateChange(self.now, replica.gpu_id, replica.model_id, replica.state, state)
        )
        replica.state = state

    def _release(self, replica: _Replica) -> None:
        self._transition(replica, "free")
        replacement = replica.replacement_model
        replica.model_id = replica.replacement_model = None
        if replacement is not None:
            self._start(replica, replacement)

    def _start(self, replica: _Replica, model: str) -> None:
        if model not in self.profiles:
            raise ValueError(f"unknown model: {model}")
        replica.model_id = model
        self._transition(replica, "warming")
        replica.ready_at_us = self.now + self.profiles[model].startup_us
        self._schedule(
            replica.ready_at_us, _Priority.READY, partial(self._ready, replica)
        )

    def _ready(self, replica: _Replica) -> None:
        self._transition(replica, "ready")
        replica.ready_since_us = self.now
