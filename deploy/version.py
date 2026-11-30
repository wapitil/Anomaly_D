"""版本信息：VERSION 文件由部署流程在开发机生成后随 rsync 同步。

内容来自 git describe（tag + commit + dirty 状态），板端启动时读取打印，
用于现场排障确认实际运行的代码版本。文件已加入 .gitignore。
"""

from pathlib import Path

_FALLBACK = "未知（缺少 VERSION 文件，部署时未生成）"


def read_version(root) -> str:
    path = Path(root) / "VERSION"
    try:
        version = path.read_text(encoding="utf-8").strip()
        if version:
            return version
    except OSError:
        pass
    return _FALLBACK
