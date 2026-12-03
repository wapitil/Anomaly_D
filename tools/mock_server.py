"""uplink 联调用的假服务器：按织网机 EfficientAD v1 协议模拟四个接口。

    python3 tools/mock_server.py

设备注册后，执行 curl 'http://127.0.0.1:8000/bind?machine=7' 模拟前端绑定。
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

REG = "/api/v1/weaving/register"
STATUS = "/api/v1/weaving/status"
ALARMS = "/api/v1/weaving/alarms"
COMMAND = "/api/v1/weaving/command"

state = {"last_mac": None, "bindings": {}, "seq": 0, "command": "none", "cmd_sent": False}


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bound(self):
        mid = state["bindings"].get(state["last_mac"])
        return bool(mid), mid

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        if self.path == REG:
            info = json.loads(raw)
            state["last_mac"] = info.get("mac")
            bound, mid = self._bound()
            print(f"[注册] mac={info.get('mac')} ip={info.get('ip')} -> {'绑定 '+str(mid) if bound else '未绑定'}")
            self._json(200, {"code": 0, "mac": info.get("mac"), "bound": bound,
                             "machine_id": mid, "machine_name": f"{mid} 号机" if bound else None})
        elif self.path == STATUS:
            info = json.loads(raw)
            bound, mid = self._bound()
            print(f"[状态] mac={info.get('mac')} status={info.get('status')} bound={bound}")
            self._json(200, {"code": 0, "machine_id": mid, "status": info.get("status")})
        elif self.path == ALARMS:
            bound, mid = self._bound()
            fields = {}
            for line in raw.decode("utf-8", "replace").split("\r\n"):
                if 'name="' in line:
                    parts = line.split('name="')[1].split('"')
                    fields[parts[0]] = True
            has_image = b"filename=" in raw
            print(f"[上报] {length} 字节 event_id={'event_id' in fields} "
                  f"mac={'mac' in fields} captured_at={'captured_at' in fields} 图片={has_image}")
            self._json(200, {"code": 0, "alarm_id": "ALM-DEMO-0001",
                             "machine_id": mid, "status": "alarm_pending"})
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
        elif self.path.startswith(COMMAND):
            mac = parse_qs(urlparse(self.path).query).get("mac", [None])[0]
            bound, mid = self._bound()
            if not state["cmd_sent"]:
                state["cmd_sent"] = True
                state["command"] = "false_alarm"
                state["seq"] += 1
            self._json(200, {"code": 0, "mac": mac, "bound": bound, "machine_id": mid,
                             "machine_name": f"{mid} 号机" if bound else None,
                             "status": "detecting", "command": state["command"],
                             "command_seq": state["seq"]})
        else:
            self._json(404, {})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print("假服务器已启动: http://127.0.0.1:8000")
    print("绑定: curl 'http://127.0.0.1:8000/bind?machine=7'")
    HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
