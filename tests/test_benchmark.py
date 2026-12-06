import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from omegaconf import OmegaConf

from serving_sim.benchmark import METRICS, load_config, measure_group, measure_request


def scrape(count: int, totals: tuple[float, ...]) -> bytes:
    lines = ['unrelated_metric{label="with a space"} 1']
    for metric, value in zip(METRICS.values(), totals):
        lines.extend([
            f'{metric}_count{{model_name="test model",engine="0"}} {count}',
            f'{metric}_sum{{model_name="test model",engine="0"}} {value}',
        ])
    return "\n".join(lines).encode()


class BenchmarkTest(unittest.TestCase):
    def test_saved_config_replays_selected_model(self):
        config = load_config(None, "small")
        self.assertEqual(list(config.sequence), ["small", "small", "small"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            OmegaConf.save(config, path, resolve=True)
            self.assertEqual(load_config(path, None), config)
            config.context_limit = 1024
            OmegaConf.save(config, path)
            with self.assertRaisesRegex(ValueError, "exceed the context limit"):
                load_config(path, None)

    def test_request_uses_its_own_metric_deltas(self):
        before = scrape(3, (1.0, 0.75, 1.5))
        response = json.dumps({"usage": {"prompt_tokens": 2, "completion_tokens": 3}}).encode()
        after = scrape(4, (1.5, 1.0, 2.25))
        with patch("serving_sim.benchmark.http", side_effect=[before, response, before, after]) as http:
            timings = measure_request("http://localhost", "test", [1, 2], 3, load_config(None, None))
        request = http.call_args_list[1].args[3]
        self.assertEqual(request["prompt"], [1, 2])
        self.assertEqual(request["max_tokens"], 3)
        self.assertTrue(request["ignore_eos"])
        self.assertEqual(timings["prefill_s"], 0.25)
        self.assertEqual(timings["decode_s"], 0.75)
        self.assertEqual(timings["decode_s_per_token"], 0.375)
        self.assertEqual(timings["ttft_s"], 0.5)

    def test_request_rejects_overlapping_metric_observations(self):
        before = scrape(3, (1.0, 0.75, 1.5))
        response = json.dumps({"usage": {"prompt_tokens": 2, "completion_tokens": 3}}).encode()
        after = scrape(5, (1.5, 1.0, 2.25))
        with (
            patch("serving_sim.benchmark.http", side_effect=[before, response, after]),
            self.assertRaisesRegex(ValueError, "expected one vLLM observation"),
        ):
            measure_request("http://localhost", "test", [1, 2], 3, load_config(None, None))

    def test_group_uses_one_histogram_delta_for_all_requests(self):
        before = scrape(3, (1.0, 0.75, 1.5))
        after = scrape(5, (2.0, 1.25, 3.0))
        with (
            patch("serving_sim.benchmark.http", side_effect=[before, after]) as http,
            patch("serving_sim.benchmark.request_completion", return_value=0.8) as request,
        ):
            result = measure_group("http://localhost", "test", [1, 2], 3, 2, load_config(None, None))
        self.assertEqual(http.call_count, 2)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(result["client_e2e_s_by_request"], [0.8, 0.8])
        self.assertEqual(result["prefill_s_sum"], 0.5)
        self.assertEqual(result["mean_decode_s_per_token"], 0.375)
