"""Pipeline throughput bench: image directory as the frame source, running the real 3-stage pipeline.

Usage from the project root on the board:
    python3 tools/bench_pipeline.py                      # data/eval_images, 30 frames
    python3 tools/bench_pipeline.py <image_dir> --frames 50

Serial baseline (evaluate_bin, single image): ~400 ms per frame (prep+BIN+post serial sum).
The pipeline should converge to the slowest segment (BIN ~185 ms); the first frame
is pipeline fill and will be slower.
"""

import argparse
import itertools
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from config import load_config  # noqa: E402
from device.device_bpu import create_bpu  # noqa: E402
from task_detection.detector import EfficientADDetector, _Pipeline  # noqa: E402
from task_detection.postprocess import load_constants  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def image_source(image_dir):
    """Infinite frame source: repeatedly feeds all images in the directory (in sort order)."""
    paths = sorted(
        path for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise SystemExit(f"no images found in {image_dir}")
    print(f"frame source: {len(paths)} images from {image_dir} (looping)")
    sequence = 0
    for path in itertools.cycle(paths):
        sequence += 1
        yield sequence, path.read_bytes()


def main():
    parser = argparse.ArgumentParser(description="EfficientAD pipeline throughput bench")
    parser.add_argument("image_dir", nargs="?", type=Path, default=Path("data/eval_images"))
    parser.add_argument("--frames", type=int, default=30, help="number of frames to run")
    parser.add_argument("--config", type=Path, default=None, help="config/pipeline.json path")
    args = parser.parse_args()

    config = load_config(args.config)
    detector = EfficientADDetector(config, ROOT)
    detector.bpu = create_bpu(
        detector.model_path, backend=detector.backend, bpu_cores=detector.bpu_cores
    )
    detector.bpu.open()
    detector.constants = load_constants(detector.constants_path)
    print(
        f"model: {detector.model_path.name} threshold={detector.threshold} "
        f"pipeline=on (bench always runs the pipeline)"
    )

    pipeline = _Pipeline(detector, frame_source=image_source(args.image_dir))
    walls = []
    try:
        for index in range(args.frames):
            start = time.perf_counter()
            result = pipeline.next_result()
            wall = (time.perf_counter() - start) * 1000
            walls.append(wall)
            print(
                f"frame {index + 1:>3}: wall={wall:7.1f} ms "
                f"score={result['score']:.4f} "
                f"prep={result['prep_ms']:.1f} infer={result['infer_ms']:.1f}"
            )
    finally:
        pipeline.stop()

    fill = walls[0]
    steady = walls[2:] if len(walls) > 4 else walls
    print(
        f"\nfirst frame (pipeline fill): {fill:.1f} ms\n"
        f"steady-state mean wall ({len(steady)} frames): {float(np.mean(steady)):.1f} ms "
        f"min={min(steady):.1f} max={max(steady):.1f}\n"
        f"serial baseline ~400 ms; pipeline target ~BIN latency (~185 ms)"
    )


if __name__ == "__main__":
    main()
