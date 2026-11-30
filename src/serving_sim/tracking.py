from collections.abc import Mapping
from pathlib import Path

try:
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException
except ModuleNotFoundError:
    MlflowClient = None
    MlflowException = None

try:
    from tensorboardX import SummaryWriter
except ModuleNotFoundError:
    SummaryWriter = None


def log_scalars(directory: Path, values: Mapping[str, int | float | None], step: int) -> None:
    """Write one set of metrics at an explicit TensorBoard step."""
    if SummaryWriter is None:
        raise ValueError("TensorBoard logging requires the tracking extra: pip install -e '.[tracking]'")
    with SummaryWriter(logdir=str(directory)) as writer:
        for tag, value in values.items():
            if value is not None:
                writer.add_scalar(tag, value, global_step=step)


def log_mlflow_run(
    directory: Path,
    experiment_name: str,
    output: Path,
    params: Mapping[str, str | int | float | bool],
    metrics: Mapping[str, int | float | None],
    step: int,
) -> str:
    """Record one local MLflow run and return its ID."""
    if MlflowClient is None:
        raise ValueError("MLflow logging requires the mlflow extra: pip install -e '.[mlflow]'")
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=f"sqlite:///{directory / 'tracking.db'}")
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        try:
            experiment_id = client.create_experiment(
                experiment_name, artifact_location=(directory / "artifacts").as_uri()
            )
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            experiment_id = client.get_experiment_by_name(experiment_name).experiment_id
    else:
        experiment_id = experiment.experiment_id

    run = client.create_run(
        experiment_id,
        run_name=f"{output.parent.name}/{output.name}",
        tags={"split": "validation", "hydra.output_dir": str(output)},
    )
    run_id = run.info.run_id
    try:
        for key, value in params.items():
            client.log_param(run_id, key, str(value))
        for key, value in metrics.items():
            if value is not None:
                client.log_metric(run_id, key, value, step=step)
        for artifact in ("resolved_config.yaml", "metrics.json"):
            client.log_artifact(run_id, str(output / artifact))
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    return run_id
