"""单次完成校准集抽样、训练、ONNX 导出与 BIN 转换。

在项目根目录运行：
    .venv/bin/python pc/run_pipeline.py --max-steps 20000
"""

import argparse
import datetime
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PC_DIR = ROOT / "pc"
MODEL_DIR = DATA / "model"
CAL_DIR = DATA / "cal_images"
OE_IMAGE = "openexplorer/ai_toolchain_ubuntu_20_x5_gpu:v1.2.8-py310"
CONTAINER_NAME = "anomaly_d_mapper"
WORKSPACE = "/data/.temporary_workspace_pipeline"
TIMESTAMP_NAME = re.compile(r"^(\d{8})_(\d{2})(\d{2})(\d{2})_\d+\.jpg$")


def deploy_names():
    config = json.loads((ROOT / "config/pipeline.json").read_text())["model"]
    return Path(config["bin"]).name, Path(config["constants"]).name


def run(cmd, **kwargs):
    print("+", " ".join(str(item) for item in cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def check_prerequisites():
    if not any((DATA / "normal").glob("*.jpg")):
        raise SystemExit(f"no normal JPGs in {DATA / 'normal'}")
    if not any((DATA / "white_point").glob("*.jpg")):
        raise SystemExit(f"no white-point JPGs in {DATA / 'white_point'}")
    if not (DATA / "imagenette2" / "train").is_dir() and not (
        DATA / "imagenette2" / "imagenette2.tgz"
    ).is_file():
        raise SystemExit("ImageNette is missing; place imagenette2.tgz in data/imagenette2/ first")
    if not (DATA / "mapper.py").is_file():
        raise SystemExit("data/mapper.py is missing")


def build_cal_images():
    buckets = defaultdict(list)
    for path in sorted((DATA / "normal").glob("*.jpg")):
        match = TIMESTAMP_NAME.match(path.name)
        if match:
            key = f"{match.group(1)}_{match.group(2)}"
        else:
            day = datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
            key = f"old_{day}"
        buckets[key].append(path)

    def pick(items, count):
        items = sorted(items, key=lambda item: item.name)
        if len(items) <= count:
            return items
        return [items[int((index + 0.5) * len(items) / count)] for index in range(count)]

    CAL_DIR.mkdir(parents=True, exist_ok=True)
    for old in CAL_DIR.glob("*.jpg"):
        old.unlink()
    selected = []
    for key in sorted(buckets):
        count = 5 if key.startswith("old_") else 2
        chosen = pick(buckets[key], count)
        selected.extend(chosen)
        print(f"cal layer {key}: pool={len(buckets[key])} picked={len(chosen)}", flush=True)
    for path in selected:
        shutil.copy2(path, CAL_DIR / path.name)
    print(f"cal images: {len(selected)} -> {CAL_DIR}", flush=True)
    return len(selected)


def ensure_container(image, name):
    if name:
        return name
    found = subprocess.run(
        ["docker", "ps", "--filter", f"ancestor={image}", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    if found:
        print(f"OE container: {found[0]}", flush=True)
        return found[0]
    run(
        [
            "docker", "run", "-d", "--name", CONTAINER_NAME,
            "-v", f"{DATA}:/data", image, "tail", "-f", "/dev/null",
        ]
    )
    return CONTAINER_NAME


def main():
    parser = argparse.ArgumentParser(
        description="Train, export ONNX and convert BIN in one run."
    )
    parser.add_argument("--max-steps", type=int, default=70_000)
    parser.add_argument("--container", default=None, help="reuse a running OE container by name")
    parser.add_argument("--image", default=OE_IMAGE)
    args = parser.parse_args()

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    print(f"run id: {run_id}", flush=True)
    check_prerequisites()
    cal_count = build_cal_images()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = MODEL_DIR / run_id
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"run directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    run(
        [
            sys.executable,
            str(PC_DIR / "train.py"),
            "--max-steps",
            str(args.max_steps),
            "--output-dir",
            str(out_dir),
        ],
        cwd=ROOT,
    )

    onnx_path = out_dir / f"model_{run_id}.onnx"
    npz_path = out_dir / f"postprocess_{run_id}.npz"
    (out_dir / "model.onnx").replace(onnx_path)
    (out_dir / "postprocess.npz").replace(npz_path)

    container = ensure_container(args.image, args.container)
    run(["docker", "exec", container, "bash", "-lc", "hb_mapper --version"])
    run(
        [
            "docker", "exec", "-w", "/data", container, "python3", "mapper.py",
            "--cal_images", "./cal_images",
            "--onnx", f"model/{run_id}/model_{run_id}.onnx",
            "--cal-sample-num", str(cal_count),
            "--output-dir", f"model/{run_id}",
            "--ws", WORKSPACE,
        ]
    )

    bin_path = out_dir / f"model_{run_id}_bayese_640x360_nv12.bin"
    for path in (onnx_path, npz_path, bin_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"missing artifact: {path}")
        print(f"artifact: {path} ({path.stat().st_size} bytes)", flush=True)

    latest = MODEL_DIR / "latest"
    if latest.is_symlink():
        latest.unlink()
    if not latest.exists():
        latest.symlink_to(run_id, target_is_directory=True)
    print(f"latest: {latest} -> {run_id}", flush=True)
    deploy_bin, deploy_constants = deploy_names()
    print(f"deploy: cp {bin_path} models/{deploy_bin}", flush=True)
    print(f"deploy: cp {npz_path} models/{deploy_constants}", flush=True)


if __name__ == "__main__":
    main()
