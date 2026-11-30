from dataclasses import dataclass
from typing import Literal, get_args

from serving_sim.allocator import ReactiveAllocator
from serving_sim.schema import ReplayRequest, Request, RunWindow
from serving_sim.simulator import ModelProfile, SimulationConfig
from serving_sim.workloads import WORKLOAD_WINDOW, Pattern, synthetic_trace

SCENARIOS = ("single", "swap", "scale", "scheduling", *get_args(Pattern))


@dataclass(frozen=True)
class Scenario:
    trace: tuple[ReplayRequest, ...]
    window: RunWindow
    config: SimulationConfig
    allocator: ReactiveAllocator | None = None


def scenario_for(name: Literal["single", "swap", "scale", "scheduling"] | Pattern, seed: int) -> Scenario:
    """Build a hand-checkable or seeded offline experiment."""
    small = ModelProfile(0, 1, 2, 16, 4)
    large = ModelProfile(4, 1, 2, 16, 4)
    first = ReplayRequest(Request("a", "small", 0, 3, 7), 2)
    second = ReplayRequest(Request("b", "large", 1, 2, 12), 1)
    if name == "single":
        return Scenario(
            (first,), RunWindow(5, 3),
            SimulationConfig({"small": small}, ("small",), 2, 1),
        )
    if name == "swap":
        return Scenario(
            (first, second), RunWindow(5, 11),
            SimulationConfig({"small": small, "large": large}, ("small",), 2, 1),
            ReactiveAllocator(),
        )
    if name == "scale":
        trace = (
            ReplayRequest(Request("a", "small", 0, 2, 30), 4),
            ReplayRequest(Request("b", "small", 1, 2, 30), 2),
            ReplayRequest(Request("c", "small", 1, 2, 30), 1),
            ReplayRequest(Request("d", "small", 1, 2, 30), 1),
        )
        return Scenario(
            trace, RunWindow(5, 26),
            SimulationConfig({"small": small}, ("small", None), 2, 1, min_ready_us=5),
            ReactiveAllocator(backlog_threshold=2),
        )
    if name == "scheduling":
        trace = (
            ReplayRequest(Request("first", "small", 0, 4, 20), 1),
            ReplayRequest(Request("urgent", "small", 0, 1, 5), 1),
        )
        return Scenario(trace, RunWindow(1, 20), SimulationConfig({"small": small}, ("small",), 2, 1))
    return Scenario(
        synthetic_trace(name, seed),
        WORKLOAD_WINDOW,
        SimulationConfig(
            models={
                "small": ModelProfile(400_000, 40, 1_000, 4_096, 96),
                "large": ModelProfile(900_000, 80, 3_000, 4_096, 96),
            },
            initial_models=("small", None),
            prefill_chunk_tokens=128,
            control_interval_us=100_000,
            min_ready_us=500_000,
        ),
        ReactiveAllocator(backlog_threshold=3),
    )
