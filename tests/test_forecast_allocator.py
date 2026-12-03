import unittest

from serving_sim.allocation_experiment import loading_gpu_seconds
from serving_sim.metrics import summarize
from serving_sim.scenarios import periodic_allocator, scenario_for
from serving_sim.schema import AllocationTick, Completion, ReplicaStateChange
from serving_sim.simulator import simulate


class ForecastAllocatorTests(unittest.TestCase):
    def test_seasonal_forecast_preloads_before_the_second_pulse(self):
        scenario = scenario_for("periodic", seed=0)
        reactive = simulate(scenario.trace, scenario.config, scenario.window, scenario.allocator)
        forecast = simulate(
            scenario.trace, scenario.config, scenario.window, periodic_allocator(scenario.config)
        )
        self.assertIn(Completion(30, "second-pulse"), reactive.events)
        self.assertIn(Completion(26, "second-pulse"), forecast.events)
        self.assertIn(
            ReplicaStateChange(21, "gpu-0", "large", "warming", "ready"), forecast.events
        )
        baseline = summarize(reactive.requests, reactive.events, scenario.window)[0]
        planned = summarize(forecast.requests, forecast.events, scenario.window)[0]
        self.assertEqual((baseline.late, planned.late), (2, 1))
        self.assertEqual(loading_gpu_seconds(forecast, scenario.window), 0.000008)

    def test_future_arrivals_cannot_change_an_earlier_forecast(self):
        scenario = scenario_for("periodic", seed=0)
        logs = []
        for trace in (scenario.trace, scenario.trace[:-1]):
            result = simulate(trace, scenario.config, scenario.window, periodic_allocator(scenario.config))
            logs.append(tuple(
                event for event in result.events
                if isinstance(event, AllocationTick) and event.time_us < 23
            ))
        self.assertEqual(logs[0], logs[1])


if __name__ == "__main__":
    unittest.main()
