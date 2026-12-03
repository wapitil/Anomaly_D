"""uplink 四步联调：绑定 -> 异常上报 -> 状态上报 -> 取命令。配合 tools/mock_server.py 使用。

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

    print("== 第 1 步：绑定 ==")
    print("等待绑定中... 请另开终端执行: curl 'http://127.0.0.1:8000/bind?machine=7'")
    mid = uplink.ensure_bound(config)
    print(f"拿到机台号: {mid}（板端身份仍是 MAC，机台号仅供显示）")
    assert mid == "7", "机台号不是 7？"

    print("== 第 2 步：异常上报 ==")
    img = Path(tempfile.mkdtemp()) / "fake.jpg"
    img.write_bytes(b"\xff\xd8" + b"fakejpeg" * 100)
    ok = uplink.post_alarm(config, img)
    print(f"上报返回: {ok}（假服务器终端应打印 event_id/mac/captured_at/图片）")

    print("== 第 3 步：状态上报 ==")
    ok = uplink.post_status(config, "detecting")
    print(f"状态上报返回: {ok}（假服务器终端应打印 [状态] 行）")

    print("== 第 4 步：取命令 ==")
    cmd, seq = uplink.fetch_command(config)
    print(f"取到命令: {cmd}, seq={seq}（首轮应为 false_alarm）")
    assert cmd == "false_alarm", "命令不是 false_alarm？"

    print("== 四步全部完成 ==")


if __name__ == "__main__":
    main()
