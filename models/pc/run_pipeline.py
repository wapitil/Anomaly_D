import argparse
import os
import subprocess
import sys
from pathlib import Path

from Anomaly_D.models.pc.common import RESULT_ROOT

PC_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train EfficientAD-S on a batch directory and export artifacts into it."
    )
    parser.add_argument(
        "batch_dir", type=Path, help="Directory holding this batch's training images"
    )
    parser.add_argument("--max-steps", type=int, default=70_000)
    return parser.parse_args()


def latest_checkpoint() -> Path:
    checkpoints = list(RESULT_ROOT.rglob("model.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint under {RESULT_ROOT}")
    return max(checkpoints, key=lambda path: path.stat().st_mtime)


def main() -> None:
    args = parse_args()
    batch_dir = args.batch_dir.resolve()
    if not batch_dir.is_dir():
        raise NotADirectoryError(batch_dir)

    env = os.environ.copy()
    env["AD_BATCH_DIR"] = str(batch_dir)

    subprocess.run(
        [sys.executable, str(PC_DIR / "train.py"), "--max-steps", str(args.max_steps)],
        cwd=PC_DIR,
        env=env,
        check=True,
    )

    checkpoint = latest_checkpoint()
    subprocess.run(
        [
            sys.executable,
            str(PC_DIR / "export_onnx.py"),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(batch_dir),
        ],
        cwd=PC_DIR,
        check=True,
    )

    print(f"Artifacts: {batch_dir / 'efficientad_s_features.onnx'}")
    print(f"Artifacts: {batch_dir / 'postprocess.npz'}")


if __name__ == "__main__":
    main()
