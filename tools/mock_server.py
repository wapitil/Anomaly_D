"""uplink 联调用的假服务器：模拟注册/绑定、异常上报、命令下发。

    python3 tools/mock_server.py

设备注册后，执行 curl 'http://127.0.0.1:8000/bind?machine=7' 模拟前端绑定。
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

state = {"last_mac": None, "bindings": {}, "cmd_sent": False}


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        if self.path == "/api/register":
            info = json.loads(raw)
            state["last_mac"] = info.get("mac")
            mid = state["bindings"].get(info.get("mac"))
            print(f"[注册] mac={info.get('mac')} ip={info.get('ip')} -> {mid or '未绑定'}")
            self._json(200, {"machine_id": mid} if mid else {})
        elif self.path == "/api/defect":
            has_image = b"filename=" in raw
            print(f"[上报] 收到 {length} 字节，含图片={has_image}")
            self._json(200, {"ok": True})
        else:
            self._json(404, {})

    def do_GET(self):
        if self.path.startswith("/bind"):
            machine = parse_qs(urlparse(self.path).query).get("machine", [None])[0]
            if state["last_mac"] and machine:
                state["bindings"][state["last_mac"]] = machine
                print(f"[绑定] {state['last_mac']} -> {machine}")
                self._json(200, {"ok": True})
            else:
                self._json(400, {"error": "先等设备注册一次，再带 machine 参数"})
        elif self.path.startswith("/api/command"):
            if state["cmd_sent"]:
                self._json(200, {})
            else:
                state["cmd_sent"] = True
                self._json(200, {"cmd": "停机"})
        else:
            self._json(404, {})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("假服务器已启动: http://127.0.0.1:8000")
    print("绑定: curl 'http://127.0.0.1:8000/bind?machine=7'")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
