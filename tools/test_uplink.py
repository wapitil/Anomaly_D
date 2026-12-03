"""uplink 三步联调：绑定 -> 上报 -> 取命令。配合 tools/mock_server.py 使用。

终端1: python3 tools/mock_server.py
终端2: python3 tools/test_uplink.py
看到"等待绑定"提示后，终端3执行: curl 'http://127.0.0.1:8000/bind?machine=7'
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import uplink
from config import load_config


def main():
    config = load_config()
    config.data["server"]["base_url"] = "http://127.0.0.1:8000"

    cache = config.resolve(config["paths"]["data_dir"]) / "machine_id"
    if cache.exists():
        cache.unlink()

    print("== 第 1 步：绑定 ==")
    print("等待绑定中... 请另开终端执行: curl 'http://127.0.0.1:8000/bind?machine=7'")
    mid = uplink._ensure_machine_id(config)
    print(f"拿到机台号: {mid}，缓存文件: {cache}")
    assert mid == "7", "机台号不是 7？"

    print("== 第 2 步：上报 ==")
    img = Path(tempfile.mkdtemp()) / "fake.jpg"
    img.write_bytes(b"\xff\xd8" + b"fakejpeg" * 100)
    ok = uplink.post(config, "anomaly", image=img, score=0.92)
    print(f"上报返回: {ok}（假服务器终端应打印 [上报] 行）")

    print("== 第 3 步：取命令 ==")
    cmd = uplink.fetch_command(config)
    print(f"取到命令: {cmd}（应为 {{'cmd': '停机'}}）")

    print("== 三步全部完成 ==")


if __name__ == "__main__":
    main()
