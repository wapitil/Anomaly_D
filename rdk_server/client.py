import json
import logging
import socket
from pathlib import Path
from urllib import error, request

logger = logging.getLogger(__name__)


def local_url_from_config(config_file):
    config = json.loads(Path(config_file).read_text(encoding="utf-8"))
    return f"http://127.0.0.1:{config['port']}"


def report_detection(
    defect_name,
    local_url,
    image_path="",
    defects=None,
    timeout=20,
    detected_at="",
):
    "把检测结果上报给本地端服务"
    payload = {
        "defect_name": defect_name,
        "image_path": image_path,
        "defects": defects or [],
        "detected_at": detected_at,
    }
    url = local_url.rstrip("/") + "/api/local/detections"

    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"本地端上报失败: HTTP {exc.code} {body}") from exc
    except (error.URLError, TimeoutError, socket.timeout) as exc:
        raise RuntimeError(f"本地端上报失败: {exc}") from exc

    logger.info("本地端上报完成: %s", result)
    return result
