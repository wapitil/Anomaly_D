import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vision.patchcore import build_normal_bank


def main():
    sample_dir = PROJECT_ROOT / "camera/images/20260725_145859"
    output_path = PROJECT_ROOT / "models/patchcore_memory_bank.npz"
    start_time = time.time()
    saved_path = build_normal_bank(sample_dir, output_path)
    end_time = time.time()
    build_time = end_time - start_time
    print(f"耗时 {build_time:.1f} 秒")  # 16.3 秒
    print(f"测试 normal bank 已保存: {saved_path}")


if __name__ == "__main__":
    main()
