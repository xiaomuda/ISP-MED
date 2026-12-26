"""Rebuild the course results from the project root. Default is cached-model replay."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(py, *args):
    print("\n> python " + " ".join(args), flush=True)
    subprocess.run([py, "-B", "-X", "utf8", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    train = parser.add_mutually_exclusive_group()
    train.add_argument("--train", action="store_true", help="Train U-Net again, then replay extensions")
    train.add_argument("--eval-only", action="store_true", help="Use an existing local trained checkpoint")
    parser.add_argument("--torch-python", default=sys.executable, help="Python containing PyTorch")
    args = parser.parse_args()
    run(sys.executable, "experiments/prepare_ludb.py")
    if args.train or args.eval_only:
        run(args.torch_python, "experiments/unet_eval.py", *(["--eval-only"] if args.eval_only else []))
    else:
        print("Offline replay from results/unet_segments.json. No network training.", flush=True)
    for script in ("scope", "v1_gate", "record_audit", "review_cases", "fusion", "paired_fusion", "streaks"):
        run(sys.executable, f"experiments/{script}.py")
    run(sys.executable, "research_agent/agent.py", "run")
    run(sys.executable, "research_agent/test_agent.py")
    run(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v")
    print("\nFinished. See results/ and research_agent/report.md.", flush=True)


if __name__ == "__main__":
    main()
