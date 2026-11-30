import tempfile
import unittest
from pathlib import Path

from serving_sim.azure import read_azure
from serving_sim.metrics import Latency, summarize
from serving_sim.schema import (
    Arrival,
    BatchStep,
    Completion,
    FirstToken,
    Rejection,
    ReplayRequest,
    ReplicaStateChange,
    Request,
    RunWindow,
)
from serving_sim.workloads import policy_requests, synthetic_trace


class ExperimentContractTests(unittest.TestCase):
    def test_one_gpu_two_model_swap(self):
        trace = (
            ReplayRequest(Request("a", "small", 0, 2, 4), 1),
            ReplayRequest(Request("b", "large", 1, 2, 8), 2),
            ReplayRequest(Request("c", "large", 2, 2, 11), 1),
            ReplayRequest(Request("d", "large", 10, 1, 15), 2),
            ReplayRequest(Request("e", "large", 12, 2, 17), 1),
        )
        window = RunWindow(arrival_cutoff_us=12, drain_us=3)
        events = (
            Arrival(0, "a"),
            Arrival(1, "b"),
            BatchStep(1, "gpu-0", "small", (("a", 2),), ()),
            ReplicaStateChange(1, "gpu-0", "small", "ready", "draining"),
            Arrival(2, "c"),
            Rejection(2, "c"),
            BatchStep(4, "gpu-0", "small", (), ("a",)),
            FirstToken(4, "a"),
            Completion(4, "a"),
            ReplicaStateChange(4, "gpu-0", "small", "draining", "free"),
            ReplicaStateChange(4, "gpu-0", "large", "free", "warming"),
            ReplicaStateChange(8, "gpu-0", "large", "warming", "ready"),
            BatchStep(9, "gpu-0", "large", (("b", 2),), ()),
            BatchStep(10, "gpu-0", "large", (), ("b",)),
            FirstToken(10, "b"),
            Arrival(10, "d"),
            BatchStep(12, "gpu-0", "large", (("d", 1),), ("b",)),
            Completion(12, "b"),
            BatchStep(14, "gpu-0", "large", (), ("d",)),
            FirstToken(14, "d"),
            BatchStep(16, "gpu-0", "large", (), ("d",)),
            Completion(16, "d"),
        )

        overall, per_model = summarize(policy_requests(trace), events, window)
        self.assertEqual(overall.arrivals, 4)
        self.assertEqual((overall.on_time, overall.late, overall.rejected, overall.unfinished),
                         (1, 1, 1, 1))
        self.assertEqual(overall.deadline_miss_rate, 0.75)
        self.assertEqual(overall.ttft, Latency(3, 9, 9))
        self.assertEqual(overall.end_to_end, Latency(2, 11, 11))
        self.assertEqual(per_model["small"].deadline_miss_rate, 0)
        self.assertEqual(per_model["large"].deadline_miss_rate, 1)

    def test_seeded_workloads(self):
        counts = {"steady": 240, "staggered": 360, "overlapping": 480, "drop": 480}
        for pattern, count in counts.items():
            with self.subTest(pattern=pattern):
                trace = synthetic_trace(pattern, seed=7)
                requests = tuple(policy_requests(trace))
                self.assertEqual(trace, synthetic_trace(pattern, seed=7))
                self.assertNotEqual(trace, synthetic_trace(pattern, seed=8))
                self.assertEqual(len(requests), count)
                self.assertEqual({r.model_id for r in requests}, {"small", "large"})
                self.assertEqual(len({r.request_id for r in requests}), count)
                arrivals = [r.arrival_us for r in requests]
                self.assertEqual(arrivals, sorted(arrivals))
                self.assertFalse(hasattr(requests[0], "output_tokens"))

    def test_azure_replay_preserves_lengths_and_row_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.csv"
            path.write_text(
                "TIMESTAMP,ContextTokens,GeneratedTokens\n"
                "2024-05-10 00:00:00.009930+00:00,2162,5\n"
                "2024-05-10 00:00:00.017335+00:00,2399,6\n"
                "2024-05-10 00:00:00.022314+00:00,76,15\n",
                encoding="utf-8",
            )
            trace = tuple(read_azure(path, trace_id="code", model_id="small",
                                     deadline_budget_us=10_000, start_us=7_000, duration_us=5_384))
        self.assertEqual(trace, (ReplayRequest(Request("azure-code-2", "small", 405, 2399, 10_405), 6),))


if __name__ == "__main__":
    unittest.main()
