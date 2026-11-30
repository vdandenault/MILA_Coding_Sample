import argparse
import json
from dataclasses import asdict
from pathlib import Path

from serving_sim.azure import AZURE_FILES, read_azure


def _replay(args: argparse.Namespace) -> None:
    for record in read_azure(
        args.raw_dir / AZURE_FILES[args.trace],
        trace_id=args.trace,
        model_id=args.model_id,
        deadline_budget_us=args.deadline_budget_us,
        start_us=args.start_us,
        duration_us=args.duration_us,
    ):
        print(json.dumps(asdict(record), separators=(",", ":")))


def main() -> None:
    """Parse command-line arguments and run the selected experiment command."""
    parser = argparse.ArgumentParser(description="Run LLM serving experiments.")
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser("replay", help="Export a window from an Azure trace as JSONL")
    replay.add_argument("trace", choices=AZURE_FILES)
    replay.add_argument("--raw-dir", type=Path, default=Path("data/raw/azure-llm-2024"))
    replay.add_argument("--model-id", required=True)
    replay.add_argument("--deadline-budget-us", type=int, required=True)
    replay.add_argument("--start-us", type=int, default=0)
    replay.add_argument("--duration-us", type=int, required=True)
    replay.set_defaults(run=_replay, parser=replay)

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, OverflowError, ValueError) as exc:
        args.parser.error(str(exc))


if __name__ == "__main__":
    main()
