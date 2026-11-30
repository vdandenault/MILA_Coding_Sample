import unittest
from dataclasses import replace
from unittest.mock import Mock

from serving_sim.allocator import Allocator, RetireReplica, StartReplica
from serving_sim.metrics import summarize
from serving_sim.scenarios import scenario_for
from serving_sim.schema import (
    BatchStep,
    Completion,
    FirstToken,
    Rejection,
    ReplayRequest,
    ReplicaStateChange,
    Request,
    RunWindow,
)
from serving_sim.simulator import simulate


class SimulatorTests(unittest.TestCase):
    def test_single_gpu_batch_schedule(self):
        scenario = scenario_for("single", seed=0)
        result = simulate(scenario.trace, scenario.config, scenario.window)
        self.assertEqual([event for event in result.events if isinstance(event, BatchStep)], [
            BatchStep(2, "gpu-0", "small", (("a", 2),), ()),
            BatchStep(3, "gpu-0", "small", (("a", 1),), ()),
            BatchStep(5, "gpu-0", "small", (), ("a",)),
            BatchStep(7, "gpu-0", "small", (), ("a",)),
        ])
        self.assertIn(FirstToken(5, "a"), result.events)
        self.assertIn(Completion(7, "a"), result.events)
        self.assertEqual(result, simulate(scenario.trace, scenario.config, scenario.window))

    def test_swap_waits_for_drain_and_load(self):
        scenario = scenario_for("swap", seed=0)
        result = simulate(scenario.trace, scenario.config, scenario.window, scenario.allocator)
        state_changes = [event for event in result.events if isinstance(event, ReplicaStateChange)]
        self.assertEqual(state_changes, [
            ReplicaStateChange(1, "gpu-0", "small", "ready", "draining"),
            ReplicaStateChange(7, "gpu-0", "small", "draining", "free"),
            ReplicaStateChange(7, "gpu-0", "large", "free", "warming"),
            ReplicaStateChange(11, "gpu-0", "large", "warming", "ready"),
        ])
        large = [event for event in result.events if isinstance(event, BatchStep) and event.model_id == "large"]
        self.assertEqual(large, [
            BatchStep(13, "gpu-0", "large", (("b", 2),), ()),
            BatchStep(15, "gpu-0", "large", (), ("b",)),
        ])
        self.assertIn(Completion(15, "b"), result.events)
        overall, _ = summarize(result.requests, result.events, scenario.window)
        self.assertEqual(overall.deadline_miss_rate, 0.5)
        no_startup = replace(
            scenario.config,
            models={model: replace(profile, startup_us=0)
                    for model, profile in scenario.config.models.items()},
        )
        warm_result = simulate(scenario.trace, no_startup, scenario.window, scenario.allocator)
        self.assertIn(Completion(11, "b"), warm_result.events)
        warm_metrics, _ = summarize(warm_result.requests, warm_result.events, scenario.window)
        self.assertEqual(warm_metrics.deadline_miss_rate, 0.0)

    def test_draining_replica_takes_no_new_requests(self):
        scenario = scenario_for("swap", seed=0)
        trace = (*scenario.trace, ReplayRequest(Request("c", "small", 2, 1, 16), 1))
        allocator = Mock(spec=Allocator)
        allocator.choose.side_effect = lambda observation: (
            RetireReplica("gpu-0", "large") if observation.backlog == {"small": 0, "large": 1}
            else None
        )
        result = simulate(trace, scenario.config, scenario.window, allocator)
        self.assertEqual(
            [event.request_id for event in result.events if isinstance(event, Completion)], ["a", "b"],
        )
        overall, _ = summarize(result.requests, result.events, scenario.window)
        self.assertEqual(overall.unfinished, 1)

    def test_kv_released_and_fifo_respected(self):
        scenario = scenario_for("single", seed=0)
        small = replace(scenario.config.models["small"], kv_capacity_tokens=7)
        config = replace(scenario.config, models={"small": small})
        trace = (
            *scenario.trace,
            ReplayRequest(Request("b", "small", 0, 2, 10), 0),
            ReplayRequest(Request("oversized", "small", 0, 4, 10), 1),
            ReplayRequest(Request("c", "small", 2, 1, 10), 1),
            ReplayRequest(Request("excluded", "small", 5, 1, 10), 1),
        )
        window = RunWindow(5, 5)
        result = simulate(trace, config, window)
        self.assertEqual(result.peak_kv_tokens, {"gpu-0": 7})
        self.assertIn(Rejection(0, "oversized"), result.events)
        self.assertIn(BatchStep(9, "gpu-0", "small", (("b", 2),), ()), result.events)
        self.assertEqual([event for event in result.events if isinstance(event, Completion)],
                         [Completion(7, "a"), Completion(9, "b")])
        overall, _ = summarize(result.requests, result.events, window)
        self.assertEqual((overall.arrivals, overall.rejected, overall.unfinished), (4, 1, 1))

    def test_temporary_second_replica(self):
        scenario = scenario_for("scale", seed=0)
        result = simulate(scenario.trace, scenario.config, scenario.window, scenario.allocator)
        self.assertEqual({
            (event.gpu_id, event.model_id) for event in result.events if isinstance(event, BatchStep)
        }, {("gpu-0", "small"), ("gpu-1", "small")})
        self.assertTrue(any(
            isinstance(event, ReplicaStateChange) and event.state == "free" for event in result.events
        ))
        overall, _ = summarize(result.requests, result.events, scenario.window)
        self.assertEqual(overall.on_time, 4)

    def test_allocator_actions_respect_constraints(self):
        scenario = scenario_for("swap", seed=0)
        config = replace(scenario.config, min_ready_us=2)
        for action, error in (
            (StartReplica("gpu-1", "large"), "unknown GPU"),
            (StartReplica("gpu-0", "large"), "occupied GPU"),
            (RetireReplica("gpu-0"), "cannot retire"),
        ):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, error):
                allocator = Mock(spec=Allocator)
                allocator.choose.return_value = action
                simulate(scenario.trace, config, scenario.window, allocator)


if __name__ == "__main__":
    unittest.main()
