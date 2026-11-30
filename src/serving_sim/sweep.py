import json
import logging
from pathlib import Path

from hydra import main as hydra_main
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from serving_sim.experiments import (
    azure_split,
    fit_predictor,
    score_scheduler,
    validate_windows,
)
from serving_sim.tracking import log_mlflow_run, log_scalars


@hydra_main(version_base="1.3", config_path="configs", config_name="sweep")
def run_sweep(config: DictConfig) -> None:
    """Fit on training data and log one validation trial per Hydra job."""
    validate_windows(config)
    training = azure_split(config, "train")
    validation = azure_split(config, "validation")
    predictor = fit_predictor(config, training)
    metrics = score_scheduler(config, predictor, validation, "validation", config.scheduler.name)
    output = Path(HydraConfig.get().runtime.output_dir)
    OmegaConf.save(config, output / "resolved_config.yaml", resolve=True)
    report = {
        "scheduler": config.scheduler.name,
        "split": "validation",
        "train_requests": len(training),
        "objective": metrics["overall"]["deadline_miss_rate"],
        "metrics": metrics,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    overall = metrics["overall"]
    scalars = {
        "validation/deadline_miss_rate": report["objective"],
        "validation/p95_ttft_us": overall["ttft"]["p95_us"],
        "validation/p95_end_to_end_us": overall["end_to_end"]["p95_us"],
        "validation/unfinished": overall["unfinished"],
    }
    scheduler_params = {
        "risk_budget": config.scheduler.risk_budget,
        "max_wait_us": config.scheduler.max_wait_us,
        "prefill_chunk_tokens": config.simulation.prefill_chunk_tokens,
    }
    if config.tracking.tensorboard:
        log_scalars(output / "tensorboard", {
            **scalars,
            **{f"params/{name}": value for name, value in scheduler_params.items()},
        }, step=0)
    logger = logging.getLogger(__name__)
    if config.tracking.mlflow:
        run_id = log_mlflow_run(
            directory=Path(config.tracking.mlflow_directory),
            experiment_name=config.tracking.mlflow_experiment,
            output=output,
            params={
                **scheduler_params,
                "scheduler": config.scheduler.name,
                "mixed_deadlines": config.data.mixed_deadlines,
                "prompt_boundaries": str(list(config.predictor.prompt_boundaries)),
                "min_bucket_samples": config.predictor.min_bucket_samples,
            },
            metrics=scalars,
            step=0,
        )
        logger.info("MLflow run %s", run_id)
    logger.info("Validation miss rate %.2f%% in %s", 100 * report["objective"], output)


if __name__ == "__main__":
    run_sweep()
