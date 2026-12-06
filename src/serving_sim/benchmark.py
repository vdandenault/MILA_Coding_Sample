"""Measure vLLM requests and model swaps on one dedicated NVIDIA GPU."""

import argparse
import importlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from importlib.metadata import version
from importlib.resources import files
from itertools import product
from pathlib import Path
from threading import Barrier, Event
from time import monotonic, sleep
from types import ModuleType
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

METRICS = {
    "ttft_s": "vllm:time_to_first_token_seconds",
    "prefill_s": "vllm:request_prefill_time_seconds",
    "decode_s": "vllm:request_decode_time_seconds",
}
LOCAL_HTTP = build_opener(ProxyHandler({}))
HISTOGRAM_SAMPLES = {
    f"{metric}_{suffix}" for metric in METRICS.values() for suffix in ("count", "sum")
}


@dataclass(frozen=True)
class BenchmarkHost:
    output: Path
    nvml: ModuleType
    device: object
    gpu_index: int
    port: int
    snapshots: dict[str, tuple[Path, Path, list[int]]]


def load_config(path: Path | None, model: str | None) -> DictConfig:
    with files("serving_sim.configs").joinpath("benchmark.yaml").open() as defaults:
        config = OmegaConf.load(defaults)
    if path is not None:
        config = OmegaConf.merge(config, OmegaConf.load(path))
    if model is not None:
        if model not in config.models:
            raise ValueError(f"unknown benchmark model: {model}")
        config.sequence = [name for name in config.sequence if name == model] or [model]
    if not config.sequence or any(name not in config.models for name in config.sequence):
        raise ValueError("sequence must contain configured model names")
    for name in set(config.sequence):
        for field in ("revision", "tokenizer_revision"):
            if not re.fullmatch(r"[0-9a-f]{40}", config.models[name][field]):
                raise ValueError(f"{name}.{field} must be a full commit SHA")
    for key in ("prompt_tokens", "output_tokens", "concurrency"):
        values = config[key]
        if not values or any(type(value) is not int or value <= 0 for value in values):
            raise ValueError(f"{key} must contain positive integers")
    if max(config.prompt_tokens) + max(config.output_tokens) > config.context_limit:
        raise ValueError("prompt plus output tokens exceed the context limit")
    if (config.repeats < 1 or config.warmup_requests < 0 or config.memory_sample_ms < 1
            or not 0 < config.gpu_memory_utilization <= 1
            or min(config.startup_timeout_s, config.request_timeout_s) <= 0):
        raise ValueError("invalid benchmark repetitions, timeouts, or memory settings")
    return config


def write_record(path: Path, **record: object) -> None:
    with path.open("a") as output:
        output.write(json.dumps(record, allow_nan=False) + "\n")


def snapshot(repo: str, revision: str, *, local_only: bool) -> Path:
    hub = importlib.import_module("huggingface_hub")
    return Path(hub.snapshot_download(
        repo, revision=revision, local_files_only=local_only,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    ))


def download(config: DictConfig, output: Path) -> None:
    for name in dict.fromkeys(config.sequence):
        model = config.models[name]
        for revision in dict.fromkeys((model.revision, model.tokenizer_revision)):
            started = monotonic()
            path = snapshot(model.repo, revision, local_only=False)
            write_record(
                output / "downloads.jsonl", model=name, repo=model.repo, revision=revision,
                snapshot=str(path), fetch_s=monotonic() - started,
            )


def http(base: str, endpoint: str, timeout: float, body: dict | None = None) -> bytes:
    request = Request(
        base + endpoint, data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with LOCAL_HTTP.open(request, timeout=timeout) as response:
        return response.read()


def histograms(metrics: bytes) -> dict[str, tuple[float, float]]:
    samples = {}
    for line in metrics.decode().splitlines():
        if not line or line.startswith("#"):
            continue
        metric = re.split(r"[{\s]", line, maxsplit=1)[0]
        if metric in HISTOGRAM_SAMPLES:
            # Ignore spaces inside Prometheus label values.
            fields = line.rsplit("}", 1)[-1].split() if "}" in line else line.split()[1:]
            value = fields[0]
            samples[metric] = samples.get(metric, 0.0) + float(value)
    return {key: (samples.get(name + "_count", 0), samples.get(name + "_sum", 0))
            for key, name in METRICS.items()}


def request_completion(
    base: str, model: str, prompt: list[int], output: int, config: DictConfig,
) -> float:
    started = monotonic()
    reply = json.loads(http(base, "/v1/completions", config.request_timeout_s, {
        "model": model, "prompt": prompt, "max_tokens": output, "ignore_eos": True,
        "temperature": 0, "seed": config.seed, "add_special_tokens": False,
    }))
    client_s = monotonic() - started
    usage = reply["usage"]
    if usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != output:
        raise ValueError(f"vLLM returned unexpected token counts: {usage}")
    return client_s


def timing_deltas(
    base: str, before: dict[str, tuple[float, float]], expected: int,
) -> dict[str, float]:
    # Responses can finish before the metrics exporter updates.
    deadline = monotonic() + 5
    while True:
        after = histograms(http(base, "/metrics", 2))
        counts = [after[key][0] - before[key][0] for key in METRICS]
        if all(count == expected for count in counts):
            break
        if any(count < 0 or count > expected for count in counts) or monotonic() >= deadline:
            target = "one" if expected == 1 else str(expected)
            unit = "observation" if expected == 1 else "observations"
            raise ValueError(f"expected {target} vLLM {unit} per histogram, got {dict(zip(METRICS, counts))}")
        sleep(0.05)
    timings = {key: after[key][1] - before[key][1] for key in METRICS}
    if any(not math.isfinite(value) or value < 0 for value in timings.values()):
        raise ValueError(f"invalid vLLM timing observations: {timings}")
    return timings


def measure_request(base: str, model: str, prompt: list[int], output: int, config: DictConfig) -> dict:
    before = histograms(http(base, "/metrics", config.request_timeout_s))
    client_s = request_completion(base, model, prompt, output, config)
    timings = timing_deltas(base, before, 1)
    return {
        **timings, "client_e2e_s": client_s, "prompt_tokens": len(prompt), "output_tokens": output,
        "decode_s_per_token": timings["decode_s"] / (output - 1) if output > 1 else None,
    }


def measure_group(
    base: str, model: str, prompt: list[int], output: int, concurrency: int, config: DictConfig,
) -> dict:
    before = histograms(http(base, "/metrics", config.request_timeout_s))
    gate = Barrier(concurrency + 1)

    def request() -> float:
        gate.wait(timeout=config.request_timeout_s)
        return request_completion(base, model, prompt, output, config)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        pending = [executor.submit(request) for _ in range(concurrency)]
        started = monotonic()
        gate.wait(timeout=config.request_timeout_s)
        client_times = [future.result() for future in pending]
        group_s = monotonic() - started
    totals = timing_deltas(base, before, concurrency)
    return {
        "concurrency": concurrency, "prompt_tokens": len(prompt), "output_tokens": output,
        "client_e2e_s_by_request": client_times, "group_client_s": group_s,
        **{f"{key}_sum": value for key, value in totals.items()},
        "mean_decode_s_per_token": totals["decode_s"] / (concurrency * (output - 1)) if output > 1 else None,
    }


@contextmanager
def server(command: list[str], env: dict[str, str], log: Path) -> Iterator[subprocess.Popen]:
    with log.open("wb") as output:
        process = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield process
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def wait_ready(process: subprocess.Popen, base: str, alias: str, deadline: float, log: Path) -> None:
    while monotonic() < deadline and process.poll() is None:
        try:
            http(base, "/health", 1)
            models = json.loads(http(base, "/v1/models", 1))
            if any(model["id"] == alias for model in models["data"]):
                return
        except (URLError, TimeoutError, ConnectionError):
            pass
        sleep(0.1)
    raise ValueError(f"vLLM failed to become ready (exit status {process.poll()}). See {log}")


def read_kv_capacity(log: Path) -> int | None:
    match = re.search(r"GPU KV cache size: ([0-9,]+) tokens", log.read_text())
    return int(match[1].replace(",", "")) if match else None


def sample_memory(nvml, device, stop: Event, interval: float, samples: list[tuple[float, int]]) -> None:
    while True:
        samples.append((monotonic(), nvml.nvmlDeviceGetMemoryInfo(device).used))
        if stop.wait(interval):
            return


def wait_for_gpu_release(nvml, device) -> None:
    deadline = monotonic() + 15
    while nvml.nvmlDeviceGetComputeRunningProcesses(device):
        if monotonic() >= deadline:
            raise ValueError("GPU still has active compute processes. Use a dedicated GPU and check the server log.")
        sleep(0.1)


def run_trial(
    config: DictConfig, host: BenchmarkHost, trial: int, name: str,
    previous: tuple[str, float] | None,
) -> float:
    output = host.output
    weights, tokenizer_path, prompt_ids = host.snapshots[name]
    previous_model, previous_retired_at = previous if previous is not None else (None, None)
    log = output / f"vllm-{trial:02d}.log"
    alias = f"benchmark-{uuid4().hex}"
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", str(weights), "--tokenizer", str(tokenizer_path), "--served-model-name", alias,
        "--host", "127.0.0.1", "--port", str(host.port), "--dtype", config.dtype,
        "--max-model-len", str(config.context_limit), "--gpu-memory-utilization", str(config.gpu_memory_utilization),
        "--tensor-parallel-size", "1", "--max-num-seqs", str(max(config.concurrency)), "--no-enable-prefix-caching",
        "--generation-config", "vllm", "--seed", str(config.seed), "--load-format", "safetensors",
    ]
    if config.enforce_eager:
        command.append("--enforce-eager")
    env = {
        # vLLM 0.11.2 parses visible device IDs as integers for NVML queries.
        **os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(host.gpu_index), "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "VLLM_CACHE_ROOT": str((output / f"cache-{trial:02d}").resolve()),
    }
    records = output / "measurements.jsonl"
    base = f"http://127.0.0.1:{host.port}"
    if config.prewarm_weights:
        for shard in sorted(weights.glob("*.safetensors")):
            with shard.open("rb") as stream:
                while stream.read(8 * 1024 * 1024):
                    pass
    cuda_cache = Path(env.get("CUDA_CACHE_PATH", Path.home() / ".nv" / "ComputeCache"))
    cuda_cache_present = cuda_cache.is_dir() and any(cuda_cache.iterdir())
    stop = Event()
    samples = []
    with ThreadPoolExecutor(max_workers=1) as executor:
        sampler = executor.submit(sample_memory, host.nvml, host.device, stop, config.memory_sample_ms / 1000, samples)
        try:
            started = monotonic()
            with server(command, env, log) as process:
                wait_ready(process, base, alias, started + config.startup_timeout_s, log)
                ready = monotonic()
                write_record(
                    records, event="ready", trial=trial, model=name, previous_model=previous_model,
                    startup_s=ready - started,
                    swap_to_ready_s=ready - previous_retired_at
                    if previous_retired_at is not None and previous_model != name else None,
                    filesystem_cache=config.filesystem_cache, weights_read_before_launch=config.prewarm_weights,
                    cuda_cache_path=str(cuda_cache), cuda_cache_present_before_launch=cuda_cache_present,
                    cuda_cache_disabled=env.get("CUDA_CACHE_DISABLE") == "1", engine_process="fresh",
                    kv_capacity_tokens=read_kv_capacity(log),
                    vllm_cache="fresh", enforce_eager=config.enforce_eager, command=command,
                )
                cases = list(product(config.prompt_tokens, config.output_tokens))
                requests = [(True, *cases[0], 1)] * config.warmup_requests
                requests.extend(
                    (False, prompt, tokens, concurrency)
                    for prompt, tokens, concurrency in product(config.prompt_tokens, config.output_tokens, config.concurrency)
                    for _ in range(config.repeats)
                )
                for index, (warmup, length, tokens, concurrency) in enumerate(requests):
                    submitted = monotonic()
                    if concurrency == 1:
                        event = "request"
                        row = measure_request(base, alias, prompt_ids[:length], tokens, config)
                        row["concurrency"] = 1
                    else:
                        event = "group"
                        row = measure_group(base, alias, prompt_ids[:length], tokens, concurrency, config)
                    write_record(
                        records, event=event, trial=trial, model=name, index=index, warmup=warmup,
                        measurement_start_since_launch_s=submitted - started, **row,
                    )
                retired_at = monotonic()
            wait_for_gpu_release(host.nvml, host.device)
            released = monotonic()
        finally:
            stop.set()
            sampler.result()
            with (output / f"memory-{trial:02d}.jsonl").open("w") as sample_file:
                for timestamp, used in samples:
                    sample_file.write(json.dumps({"since_launch_s": timestamp - started, "gpu_used_bytes": used}) + "\n")
    write_record(
        records, event="released", trial=trial, model=name, release_s=released - retired_at,
        peak_gpu_used_bytes=max(used for _, used in samples), gpu_memory_samples=len(samples),
    )
    return retired_at


def prepare_snapshots(config: DictConfig) -> dict[str, tuple[Path, Path, list[int]]]:
    transformers = importlib.import_module("transformers")
    snapshots = {}
    for name in dict.fromkeys(config.sequence):
        model = config.models[name]
        weights = snapshot(model.repo, model.revision, local_only=True)
        tokenizer_path = snapshot(model.repo, model.tokenizer_revision, local_only=True)
        tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        ids = tokenizer.encode(config.prompt, add_special_tokens=False)
        if not ids:
            raise ValueError("the configured prompt tokenizes to an empty sequence")
        length = max(config.prompt_tokens)
        snapshots[name] = weights, tokenizer_path, ids * math.ceil(length / len(ids))
    return snapshots


def benchmark(config: DictConfig, output: Path, gpu_index: int, port: int) -> None:
    if platform.system() != "Linux":
        raise ValueError("live benchmarking requires a Linux host with an NVIDIA GPU")
    installed_vllm = version("vllm")
    if installed_vllm != config.vllm_version:
        raise ValueError(f"benchmark requires vLLM {config.vllm_version}, found {installed_vllm}")
    nvml = importlib.import_module("pynvml")
    torch = importlib.import_module("torch")
    snapshots = prepare_snapshots(config)
    nvml.nvmlInit()
    try:
        device = nvml.nvmlDeviceGetHandleByIndex(gpu_index)
        gpu_uuid = nvml.nvmlDeviceGetUUID(device)
        if nvml.nvmlDeviceGetComputeRunningProcesses(device):
            raise ValueError("the selected GPU already has compute processes")
        (output / "environment.json").write_text(json.dumps({
            "platform": platform.platform(), "python": platform.python_version(),
            "packages": {package: version(package) for package in (
                "vllm", "torch", "transformers", "tokenizers", "huggingface-hub", "nvidia-ml-py",
            )},
            "torch_cuda": torch.version.cuda, "driver": nvml.nvmlSystemGetDriverVersion(),
            "gpu": nvml.nvmlDeviceGetName(device), "gpu_uuid": gpu_uuid, "gpu_index": gpu_index,
            "gpu_total_bytes": nvml.nvmlDeviceGetMemoryInfo(device).total, "port": port,
        }, indent=2) + "\n")
        host = BenchmarkHost(output, nvml, device, gpu_index, port, snapshots)
        previous = None
        for trial, name in enumerate(config.sequence, start=1):
            print(f"Launch {trial}/{len(config.sequence)} on GPU {gpu_index}: {name}", file=sys.stderr)
            retired_at = run_trial(config, host, trial, name, previous)
            previous = (name, retired_at)
    finally:
        nvml.nvmlShutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "run"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", help="Keep only launches of this model from the saved sequence")
    parser.add_argument("--output", type=Path, required=True, help="Create a new directory for raw data and config")
    parser.add_argument("--gpu", type=int, default=0, help="Physical GPU index as reported by nvidia-smi")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        config = load_config(args.config, args.model)
        if args.action == "run" and platform.system() != "Linux":
            raise ValueError("live benchmarking requires a Linux host with an NVIDIA GPU")
        if args.gpu < 0 or not 1 <= args.port <= 65535:
            raise ValueError("GPU index must be nonnegative and port must be in 1–65535")
        args.output.mkdir(parents=True)
        OmegaConf.save(config, args.output / "config.yaml", resolve=True)
        if args.action == "download":
            download(config, args.output)
        else:
            benchmark(config, args.output, args.gpu, args.port)
    except (ImportError, OSError, ValueError, OmegaConfBaseException) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
