from dataclasses import dataclass
from typing import Protocol

from serving_sim.schema import ReplicaState


@dataclass(frozen=True)
class ReplicaObservation:
    gpu_id: str
    state: ReplicaState
    model_id: str | None
    replacement_model: str | None
    can_retire: bool


@dataclass(frozen=True)
class AllocationObservation:
    backlog: dict[str, int]
    replicas: tuple[ReplicaObservation, ...]


@dataclass(frozen=True)
class StartReplica:
    gpu_id: str
    model_id: str


@dataclass(frozen=True)
class RetireReplica:
    gpu_id: str
    replacement_model: str | None = None


AllocationAction = StartReplica | RetireReplica


class Allocator(Protocol):
    def choose(self, observation: AllocationObservation) -> AllocationAction | None:
        """Choose one replica action using the current observation."""


@dataclass(frozen=True)
class ReactiveAllocator:
    backlog_threshold: int = 1

    def __post_init__(self) -> None:
        if self.backlog_threshold <= 0:
            raise ValueError("backlog threshold must be positive")

    def choose(self, observation: AllocationObservation) -> AllocationAction | None:
        """Add capacity for backlogged models and retire unneeded replicas."""
        counts = dict.fromkeys(observation.backlog, 0)
        for replica in observation.replicas:
            model_id = replica.replacement_model if replica.state == "draining" else replica.model_id
            if model_id is not None:
                counts[model_id] += 1

        desired = {
            model: (depth + self.backlog_threshold - 1) // self.backlog_threshold
            if depth >= self.backlog_threshold or (depth and counts[model] == 0)
            else 0
            for model, depth in observation.backlog.items()
        }
        donors = [
            replica for replica in reversed(observation.replicas)
            if replica.can_retire and replica.model_id is not None
            and observation.backlog[replica.model_id] == 0
        ]
        for model in sorted(
            desired, key=lambda model: (counts[model] > 0, -observation.backlog[model], model)
        ):
            if desired[model] <= counts[model]:
                continue
            free = next((replica for replica in observation.replicas if replica.state == "free"), None)
            if free is not None:
                return StartReplica(free.gpu_id, model)
            if donors:
                return RetireReplica(donors[0].gpu_id, replacement_model=model)

        for donor in donors:
            if counts[donor.model_id] > 1:
                return RetireReplica(donor.gpu_id)
        return None
