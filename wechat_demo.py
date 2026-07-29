import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "wechat_config.json"

ACCESS_TOKEN_URL = "https://api.weixin.qq.com/cgi-bin/token"
TEMPLATE_MESSAGE_URL = "https://api.weixin.qq.com/cgi-bin/message/template/send"
GRANT_TYPE = "client_credential"
HTTP_TIMEOUT = 10
TOKEN_EXPIRE_MARGIN = 300
DEFAULT_WECHAT_TOKEN = "anomaly_wechat_token"

WECHAT_APP_ID = "app_id"
WECHAT_APP_SECRET = "app_secret"
WECHAT_TOKEN = "token"
WECHAT_TEMPLATE_ID = "template_id"
WECHAT_OPENIDS = "openids"
WECHAT_PAGE_URL = "page_url"

access_token_cache = {
    "value": "",
    "expires_at": 0,
}


def verify_signature(signature, timestamp, nonce, token):
    values = [token, timestamp, nonce]
    values.sort()
    digest = hashlib.sha1("".join(values).encode()).hexdigest()
    return digest == signature


def verify_callback(signature, timestamp, nonce, echostr):
    token = load_callback_token()
    if not verify_signature(signature, timestamp, nonce, token):
        return "invalid signature"
    return echostr


def send_demo_alert():
    config = load_config()
    access_token = get_access_token(config)
    results = []

    for openid in config[WECHAT_OPENIDS]:
        results.append(
            send_template_message(
                config,
                access_token,
                openid,
                "demo-device-001",
                "这是一条代码触发的微信测试通知",
                now_text(),
            )
        )

    return {
        "ok": True,
        "sent": len(results),
        "results": results,
    }


def send_defect_alert(device_code, defect_name, defect_at, ticket=None):
    config = load_config()
    access_token = get_access_token(config)
    results = []
    content = f"检测到缺陷 {defect_name}，请确认是否需要停机"
    alert_time = defect_at or now_text()

    for openid in config[WECHAT_OPENIDS]:
        results.append(
            send_template_message(
                config,
                access_token,
                openid,
                device_code,
                content,
                alert_time,
                ticket,
            )
        )

    return {
        "ok": True,
        "sent": len(results),
        "results": results,
    }


def send_template_message(
    config,
    access_token,
    openid,
    device_code,
    content,
    message_time,
    ticket=None,
):
    payload = {
        "touser": openid,
        "template_id": config[WECHAT_TEMPLATE_ID],
        "url": message_url(config, device_code, ticket),
        "data": {
            "device": {"value": device_code},
            "content": {"value": content},
            "time": {"value": message_time},
        },
    }
    url = f"{TEMPLATE_MESSAGE_URL}?access_token={access_token}"
    return post_json(url, payload)


def message_url(config, device_code, ticket=None):
    base_url = config.get(WECHAT_PAGE_URL, "")
    if not base_url:
        return ""
    query = {"device": device_code}
    if ticket:
        query["ticket"] = ticket
    return f"{base_url}?{urlencode(query)}"


def now_text():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def get_access_token(config):
    now = int(time.time())
    if access_token_cache["value"] and access_token_cache["expires_at"] > now:
        return access_token_cache["value"]

    query = urlencode(
        {
            "grant_type": GRANT_TYPE,
            "appid": config[WECHAT_APP_ID],
            "secret": config[WECHAT_APP_SECRET],
        }
    )
    result = get_json(f"{ACCESS_TOKEN_URL}?{query}")

    access_token_cache["value"] = result["access_token"]
    access_token_cache["expires_at"] = now + result["expires_in"] - TOKEN_EXPIRE_MARGIN
    return access_token_cache["value"]


def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as file:
        return json.load(file)["wechat"]


def load_callback_token():
    if not CONFIG_PATH.exists():
        return DEFAULT_WECHAT_TOKEN
    return load_config()[WECHAT_TOKEN]


def get_json(url):
    with urlopen(url, timeout=HTTP_TIMEOUT) as response:
        return json.loads(response.read().decode())


def post_json(url, payload):
    body = json.dumps(payload, ensure_ascii=False).encode()
    request = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=HTTP_TIMEOUT) as response:
        return json.loads(response.read().decode())
