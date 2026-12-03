import logging
import os
import sys

LOG_LEVEL_ENV = "SERVING_SIM_LOG_LEVEL"
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def configure_logging() -> None:
    """Set the CLI level and pass it to Hydra and the optional MLflow tracker."""
    level = os.environ.get(LOG_LEVEL_ENV, "INFO").strip().upper()
    if level not in LOG_LEVELS:
        raise ValueError(f"{LOG_LEVEL_ENV} must be one of {', '.join(LOG_LEVELS)}")
    os.environ[LOG_LEVEL_ENV] = level
    os.environ["MLFLOW_LOGGING_LEVEL"] = level
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
