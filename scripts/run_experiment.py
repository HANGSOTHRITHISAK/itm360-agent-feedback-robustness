# CLI entry point for running the feedback robustness experiment.

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from feedback_robustness.experiment import (
    load_config,
    run_analyze,
    run_evaluate,
    run_initial,
    run_reviews,
    run_visible,
    stop_docker_for_inference,
)


# Run one requested phase or follow the saved-artifact dependencies from start to finish.
def main():
    parser = argparse.ArgumentParser(description="Run the A-E feedback robustness experiment.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / ".cache/run-01")
    parser.add_argument("--hf-cache", type=Path, default=ROOT / ".cache/qwen")
    parser.add_argument(
        "--phase",
        choices=("all", "initial", "visible", "reviews", "evaluate", "analyze"),
        default="all",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    phases = ("initial", "visible", "reviews", "evaluate", "analyze") if args.phase == "all" else (args.phase,)
    for phase in phases:
        print(f"==> Running phase: {phase}", flush=True)
        if phase in ("initial", "reviews"):
            stop_docker_for_inference()
        elif phase in ("visible", "evaluate"):
            subprocess.run(["docker", "desktop", "start", "--timeout", "60"], check=False)

        if phase == "initial":
            run_initial(config, args.out_dir, args.hf_cache)
        elif phase == "visible":
            run_visible(config, args.out_dir)
        elif phase == "reviews":
            run_reviews(config, args.out_dir, args.hf_cache)
        elif phase == "evaluate":
            run_evaluate(config, args.out_dir)
        elif phase == "analyze":
            run_analyze(config, args.out_dir)


if __name__ == "__main__":
    main()
