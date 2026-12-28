"""Run the joint GIFGen-Bench evaluator on local submissions."""
import argparse
from pathlib import Path
from .evaluate import METRICS, run


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks", description=__doc__)
    parser.add_argument("mode", choices=["prepare", "judge", "reduce"],
                        help="Build requests offline, run Astra, or reduce existing answers offline")
    parser.add_argument("--data", type=Path, required=True, help="External directory containing benchmark.json")
    parser.add_argument("--submissions", type=Path, required=True, help="Directory with one folder per case ID")
    parser.add_argument("--output", type=Path, required=True, help="Directory for requests, judgments and scores")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", help="Select one ID. Repeat for additional IDs.")
    selection.add_argument("--subset", choices=("bundled", "text"),
                           help="Select tasks with bundled inputs or text prompts only. Default: all tasks.")
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=METRICS)
    parser.add_argument("--exclude-metrics", nargs="+", choices=METRICS, default=[])
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    parser.add_argument("--bim-model", type=Path, help="BiM-VFI FP32 ONNX model for M5")
    parser.add_argument("--export-images", action="store_true", help="Save judge attachments in request order")
    args = parser.parse_args(argv)
    for key in ("data", "submissions", "output"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
