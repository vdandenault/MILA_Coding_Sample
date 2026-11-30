from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Request:
    """Fields visible to a policy once the request arrives."""

    request_id: str
    model_id: str
    arrival_us: int
    prompt_tokens: int
    deadline_us: int

    def __post_init__(self) -> None:
        if not self.request_id or not self.model_id:
            raise ValueError("request and model IDs must be nonempty")
        if self.arrival_us < 0 or self.deadline_us < self.arrival_us:
            raise ValueError("require 0 <= arrival_us <= deadline_us")
        if self.prompt_tokens < 0:
            raise ValueError("prompt_tokens must be nonnegative")


@dataclass(frozen=True)
class ReplayRequest:
    """Simulator input. Pass only the Request to policies."""

    request: Request
    output_tokens: int

    def __post_init__(self) -> None:
        if self.output_tokens < 0:
            raise ValueError("output_tokens must be nonnegative")


@dataclass(frozen=True)
class RunWindow:
    arrival_cutoff_us: int
    drain_us: int

    def __post_init__(self) -> None:
        if self.arrival_cutoff_us <= 0 or self.drain_us < 0:
            raise ValueError("arrival cutoff must be positive and drain nonnegative")

    @property
    def end_us(self) -> int:
        return self.arrival_cutoff_us + self.drain_us


@dataclass(frozen=True)
class Arrival:
    time_us: int
    request_id: str
    kind: Literal["arrival"] = field(init=False, default="arrival")


@dataclass(frozen=True)
class FirstToken:
    time_us: int
    request_id: str
    kind: Literal["first_token"] = field(init=False, default="first_token")


@dataclass(frozen=True)
class Completion:
    time_us: int
    request_id: str
    kind: Literal["completion"] = field(init=False, default="completion")


@dataclass(frozen=True)
class Rejection:
    time_us: int
    request_id: str
    kind: Literal["rejection"] = field(init=False, default="rejection")


@dataclass(frozen=True)
class BatchStep:
    """Work performed in a GPU iteration ending at time_us."""

    time_us: int
    gpu_id: str
    model_id: str
    prefill_tokens: tuple[tuple[str, int], ...]
    decode_request_ids: tuple[str, ...]
    kind: Literal["batch_step"] = field(init=False, default="batch_step")


ReplicaState = Literal["free", "warming", "ready", "draining"]


@dataclass(frozen=True)
class ReplicaStateChange:
    time_us: int
    gpu_id: str
    model_id: str
    previous_state: ReplicaState
    state: ReplicaState
    kind: Literal["replica_state_change"] = field(init=False, default="replica_state_change")


@dataclass(frozen=True)
class BatchAlternative:
    admit: str | None
    prefill: tuple[str, int] | None
    decode: tuple[str, ...]
    duration_us: int
    max_miss_probability: float
    violation: float


@dataclass(frozen=True)
class ScheduleDecision:
    time_us: int
    gpu_id: str
    selected_index: int
    alternatives: tuple[BatchAlternative, ...]
    enforced_progress: str | None = None
    kind: Literal["schedule_decision"] = field(init=False, default="schedule_decision")


Event = Arrival | FirstToken | Completion | Rejection | BatchStep | ReplicaStateChange | ScheduleDecision
