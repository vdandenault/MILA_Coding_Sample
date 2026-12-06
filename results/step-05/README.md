# Step 5 results

The [handoff](../../NEXT_STEPS.MD#step-5--calibrate-on-one-gpu) summarizes the results and the next experiment.

## Reports

| File | Contents |
| --- | --- |
| [timing-batch.json](reports/timing-batch.json) | Batch-aware timing profiles, fresh held-out errors, and swap comparison |
| [timing-linear.json](reports/timing-linear.json) | Earlier linear fit and its held-out errors |
| [allocator-extended.json](reports/allocator-extended.json) | Startup sensitivity on the 60-second Azure holdout |
| [allocator-short.json](reports/allocator-short.json) | Startup sensitivity on the original 447 requests, including the reproduced Step 4 baseline |

## Runs

| Run | Contents |
| --- | --- |
| [serial](runs/serial) and [serial-repeat](runs/serial-repeat) | Single-request measurements and swaps in both directions |
| [sweep](runs/sweep) | Calibration measurements at concurrency 1, 2, and 4 |
| [holdout-batch](runs/holdout-batch) and [holdout-linear](runs/holdout-linear) | Independent timing validation measurements |
| [smoke-1p5b](runs/smoke-1p5b) | First successful 1.5B GPU smoke run |
| [download-1p5b](runs/download-1p5b) and [download-7b](runs/download-7b) | Successful model fetch durations |

Each run has a resolved `config.yaml`. GPU runs also contain `environment.json`, `measurements.jsonl`, and one `memory.jsonl` with GPU memory samples labeled by launch. Portable copies omit the original launch command, local cache paths, and GPU UUID. KV capacity was recovered from the original server logs and is included in readiness rows. Full Azure inputs, model weights, caches, server logs, and failed attempts live outside the results tree.

## Reproduce on another machine

Install the CPU package with `python -m pip install -e .` to regenerate the timing report from the checked-in measurements. Run this from the repository root.

```sh
mkdir -p data/calibration
python -m serving_sim.calibration \
    --sweep results/step-05/runs/sweep \
    --holdout results/step-05/runs/holdout-batch \
    --startup-run results/step-05/runs/serial \
    --startup-run results/step-05/runs/serial-repeat \
    --output data/calibration/batch-timing-report.json
```

To reproduce the extended allocator report, download both CSVs from the [Azure trace release](../../README.md#download-azure-llm-inference-trace-2024). Add `--azure-dir data/raw/azure-llm-2024 --extended-azure` to the command and use a new output file. The original workspace used the first 1 MiB of each CSV, trimmed to complete lines. Those prefixes cover all configured train and test windows.

Install the [benchmark extra](../../README.md#start-single-gpu-calibration) and fetch the model snapshots before running vLLM on a new host. The resolved configs pin the model and tokenizer commits. Use `results/step-06/` for the next experiment's selected runs and reports, and `data/` for local work in progress.
