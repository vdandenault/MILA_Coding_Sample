# Experiment results

The [handoff](../NEXT_STEPS.MD) summarizes the results and the next experiment.

## Step 4 and 5 visualizations

Open the [results walkthrough](visualizations/index.html) to watch the animation and inspect the five figures. Use the individual SVG files in `visualizations/figures/` and the [MP4](visualizations/serving-results.mp4) as standalone web assets.

To regenerate the figures and the Manim Community animation from the repository root with `uv`, run:

```sh
uv run --no-project --python 3.12 --with-editable . --with matplotlib==3.11.2 \
    python results/visualizations/render_figures.py --png-dir build/result-figures
uv run --no-project --python 3.12 --with-editable . --with manim==0.22.1 \
    manim -r 1920,1080 --fps 30 --media_dir build/manim \
    results/visualizations/animate.py ServingResults
cp build/manim/videos/animate/1080p30/ServingResults.mp4 \
    results/visualizations/serving-results.mp4
```

The SVGs use the saved reports and the CPU-only periodic fixture. Rendering the video also requires the system dependencies for [Manim Community](https://github.com/ManimCommunity/manim/#installation). The video uses Georgia and Arial.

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
    --sweep results/runs/sweep \
    --holdout results/runs/holdout-batch \
    --startup-run results/runs/serial \
    --startup-run results/runs/serial-repeat \
    --output data/calibration/batch-timing-report.json
```

To reproduce the extended allocator report, download both CSVs from the [Azure trace release](../README.md#download-azure-llm-inference-trace-2024). Add `--azure-dir data/raw/azure-llm-2024 --extended-azure` to the command and use a new output file. The original workspace used the first 1 MiB of each CSV, trimmed to complete lines. Those prefixes cover all configured train and test windows.

Install the [benchmark extra](../README.md#start-single-gpu-calibration) and fetch the model snapshots before running vLLM on a new host. The resolved configs pin the model and tokenizer commits. Add future runs under `runs/` and reports under `reports/`. Use `data/` for local work in progress.
