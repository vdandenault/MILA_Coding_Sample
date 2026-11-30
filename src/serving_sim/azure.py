import csv
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

from serving_sim.schema import ReplayRequest, Request

AZURE_FILES = {
    "code": "AzureLLMInferenceTrace_code_1week.csv",
    "conversation": "AzureLLMInferenceTrace_conv_1week.csv",
}
AZURE_COLUMNS = {"TIMESTAMP", "ContextTokens", "GeneratedTokens"}


def read_azure(
    path: Path,
    trace_id: str,
    model_id: str,
    deadline_budget_us: int,
    duration_us: int,
    start_us: int = 0,
) -> Iterator[ReplayRequest]:
    """Stream an Azure trace window measured from the CSV's first timestamp."""
    if not trace_id or not model_id:
        raise ValueError("trace and model IDs must be nonempty")
    if deadline_budget_us <= 0 or start_us < 0 or duration_us <= 0:
        raise ValueError("deadline budget and duration must be positive, start nonnegative")

    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if set(reader.fieldnames or ()) != AZURE_COLUMNS:
            raise ValueError(f"{path}: expected {', '.join(sorted(AZURE_COLUMNS))}")

        window_start = previous = None
        for row_number, row in enumerate(reader, start=1):
            try:
                timestamp = datetime.fromisoformat(row["TIMESTAMP"])
                if timestamp.utcoffset() is None:
                    raise ValueError("expected a timezone-aware timestamp")
                if previous is not None and timestamp < previous:
                    raise ValueError("timestamps must be in chronological order")
                previous = timestamp
                if window_start is None:
                    window_start = timestamp + timedelta(microseconds=start_us)

                arrival_us = (timestamp - window_start) // timedelta(microseconds=1)
                if arrival_us >= duration_us:
                    break
                if arrival_us < 0:
                    continue

                yield ReplayRequest(
                    request=Request(
                        request_id=f"azure-{trace_id}-{row_number}",
                        model_id=model_id,
                        arrival_us=arrival_us,
                        prompt_tokens=int(row["ContextTokens"]),
                        deadline_us=arrival_us + deadline_budget_us,
                    ),
                    output_tokens=int(row["GeneratedTokens"]),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
