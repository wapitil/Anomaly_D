"""测试期数据清理：调用服务端管理接口清除裂图或全部测试记录，保留机台与设备绑定。

用法（任意可访问服务器的机器）：
    python3 tools/cleanup_test_data.py                          # 仅清理裂图记录（默认 all 范围）
    python3 tools/cleanup_test_data.py --mode all               # 清空全部测试记录及对应图片
    python3 tools/cleanup_test_data.py --mode broken --scope weaving
    python3 tools/cleanup_test_data.py --url http://192.168.1.158:5180
    python3 tools/cleanup_test_data.py --yes                    # 跳过交互确认

服务端需已部署含 /api/v1/admin/cleanup-test-data 的程序；生产启用鉴权时需先登录。
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:5180"
PATH = "/api/v1/admin/cleanup-test-data"


def main() -> int:
    parser = argparse.ArgumentParser(description="清理测试期裂图或全部记录（保留绑定）")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"服务器地址，默认 {DEFAULT_URL}")
    parser.add_argument("--mode", choices=["broken", "all"], default="broken",
                        help="broken=仅清裂图记录；all=清空全部测试记录及图片")
    parser.add_argument("--scope", choices=["all", "spray", "weaving"], default="all",
                        help="all=喷涂+织网；spray=仅喷涂；weaving=仅织网")
    parser.add_argument("--yes", action="store_true", help="跳过交互确认")
    args = parser.parse_args()

    mode_desc = "仅清理图片已不存在的裂图记录" if args.mode == "broken" else "清空全部测试记录及对应图片"
    scope_desc = {"all": "喷涂与织网", "spray": "仅喷涂", "weaving": "仅织网"}[args.scope]
    if not args.yes:
        print(f"将执行：{mode_desc}（{scope_desc}）")
        print("机台与设备绑定会保留，活动报警不会被删除；删除不可恢复。")
        if input("确认执行？输入 yes 继续：").strip().lower() != "yes":
            print("已取消")
            return 0

    url = args.url.rstrip("/") + PATH
    body = json.dumps({"mode": args.mode, "scope": args.scope}).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        print(f"清理失败：HTTP {exc.code} {detail}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"清理失败：{exc}", file=sys.stderr)
        return 1

    if payload.get("code") != 0:
        print(f"清理失败：{payload.get('message') or payload}", file=sys.stderr)
        return 1

    d = payload.get("data") or {}
    print("清理完成："
          f"喷涂删除 {d.get('spray_removed', 0)} 条/图 {d.get('spray_images_deleted', 0)}，"
          f"织网删除 {d.get('weaving_removed', 0)} 条/图 {d.get('weaving_images_deleted', 0)}，"
          f"保留活动报警 {d.get('weaving_active_kept', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
