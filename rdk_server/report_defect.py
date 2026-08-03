import argparse
import json
import sys
from pathlib import Path
from urllib import error, request

from rdk_server.client import local_url_from_config, report_detection
from rdk_server.server import start_local_server_in_background

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).with_name("local_config.json")
TEST_IMAGE = PROJECT_DIR / "docs" / "imgs" / "detection.jpg"


def local_server_is_ready(local_url):
    try:
        with request.urlopen(local_url + "/api/local/status", timeout=1):
            return True
    except (error.URLError, TimeoutError, ConnectionError):
        return False


def ensure_local_server(config_path, local_url):
    if local_server_is_ready(local_url):
        return

    print("本地 RDK Server 未运行，正在启动...")
    start_local_server_in_background(config_path)


def parse_args():
    parser = argparse.ArgumentParser(description="模拟视觉程序上报一次布面异常")
    parser.add_argument("defect_name", nargs="?", default="布面异常")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--local-url")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    local_url = args.local_url or local_url_from_config(config_path)

    if not TEST_IMAGE.is_file():
        print(f"错误: 测试图片不存在: {TEST_IMAGE}", file=sys.stderr)
        return 1

    try:
        ensure_local_server(config_path, local_url)
        result = report_detection(
            args.defect_name,
            local_url=local_url,
            image_path=str(TEST_IMAGE),
            defects=[],
        )
    except RuntimeError as exc:
        print(f"上报失败: {exc}", file=sys.stderr)
        return 1

    print(f"测试图片: {TEST_IMAGE}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get("reported"):
        print("上报未发送到总服务器，设备可能已处于缺陷锁定状态", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
