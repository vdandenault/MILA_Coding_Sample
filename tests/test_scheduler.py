import unittest

from serving_sim.experiments import scheduler_for, toy_predictor
from serving_sim.predictor import LengthPredictor, calibration
from serving_sim.scenarios import scenario_for
from serving_sim.scheduler import (
    BatchObservation,
    BatchPlan,
    DeadlineScheduler,
    Progress,
)
from serving_sim.schema import Completion, ReplayRequest, Request, ScheduleDecision
from serving_sim.simulator import simulate


class SchedulerTests(unittest.TestCase):
    def test_batch_duration_charges_marginal_cost_only_for_extra_decoders(self):
        observation = BatchObservation(
            now_us=0, active=(), waiting=(), kv_free_tokens=16, output_reserve_tokens=4,
            chunk_tokens=4, prefill_us_per_token=2, decode_us_per_token=10, decode_us_per_extra_token=3,
        )
        self.assertEqual(observation.duration(BatchPlan(None, ("prefill", 4), ())), 8)
        self.assertEqual(observation.duration(BatchPlan(None, None, ("first",))), 10)
        self.assertEqual(observation.duration(BatchPlan(None, ("prefill", 4), ("first", "second"))), 21)

    def test_fixed_placement_fifo_and_edf(self):
        scenario = scenario_for("scheduling", seed=0)
        for name, urgent_completion in (("fifo", 9), ("edf", 5)):
            with self.subTest(name=name):
                result = simulate(
                    scenario.trace, scenario.config, scenario.window, scheduler=scheduler_for(name)
                )
                self.assertIn(Completion(urgent_completion, "urgent"), result.events)

    def test_deadline_risk_explains_admission(self):
        scenario = scenario_for("scheduling", seed=0)
        scheduler = DeadlineScheduler(toy_predictor(), explain=True)
        result = simulate(scenario.trace, scenario.config, scenario.window, scheduler=scheduler)
        choice = next(event for event in result.events if isinstance(event, ScheduleDecision))
        self.assertEqual(choice.alternatives[choice.selected_index].admit, "urgent")
        self.assertEqual(choice.alternatives[choice.selected_index].max_miss_probability, 0)
        self.assertTrue(all(option.violation > 0 for option in choice.alternatives if option.admit == "first"))
        self.assertIn(Completion(5, "urgent"), result.events)

    def test_deadline_fallback_minimizes_violation(self):
        observation = BatchObservation(
            now_us=0,
            active=(Progress(Request("decoding", "small", 0, 0, 1)),),
            waiting=(Request("fits", "small", 0, 1, 4), Request("over-kv", "small", 0, 8, 9)),
            kv_free_tokens=5,
            output_reserve_tokens=4,
            chunk_tokens=2,
            prefill_us_per_token=1,
            decode_us_per_token=2,
        )
        decision = DeadlineScheduler(toy_predictor(), explain=True).choose(observation)
        self.assertTrue(all(score.violation > 0 for score in decision.scores))
        self.assertTrue(all(score.plan.admit != "over-kv" for score in decision.scores))
        selected = next(score for score in decision.scores if score.plan == decision.plan)
        self.assertEqual(selected.violation, min(score.violation for score in decision.scores))

    def test_age_guarantees_progress_on_old_active_request(self):
        observation = BatchObservation(
            now_us=10,
            active=(
                Progress(Request("old", "small", 0, 0, 50)),
                Progress(Request("urgent", "small", 9, 0, 12)),
            ),
            waiting=(),
            kv_free_tokens=2,
            output_reserve_tokens=1,
            chunk_tokens=2,
            prefill_us_per_token=1,
            decode_us_per_token=2,
        )
        decision = DeadlineScheduler(toy_predictor(), max_wait_us=10).choose(observation)
        self.assertEqual(decision.enforced_progress, "old")
        self.assertIn("old", decision.plan.decode)

    def test_predictions_condition_on_survival_and_calibrate(self):
        records = [
            ReplayRequest(Request(str(index), "small", 0, 32, 50), length)
            for index, length in enumerate((0, 2, 3, 3, 8, 10, 10, 12))
        ]
        predictor = LengthPredictor.fit(records)
        estimate = predictor.predict(records[0].request, generated=3)
        self.assertEqual(estimate.quantile(0.5), 7)
        self.assertEqual(estimate.exceeds(7), 0.25)
        self.assertEqual(predictor.predict(records[0].request, 3, conditional=False).quantile(0.5), 3)
        held_out = [ReplayRequest(Request("held-out", "small", 0, 32, 50), 4)]
        self.assertEqual(calibration(predictor, held_out), [{
            "model_id": "small", "generated_tokens": 0, "samples": 1,
            "p50_coverage": 0.0, "p90_coverage": 1.0,
        }])


if __name__ == "__main__":
    unittest.main()
