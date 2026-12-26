"""配置加载。

优先级: 内置默认值 < 配置文件 < 命令行覆盖(由 main 处理)。

默认格式是 JSON(标准库解析, 开箱即用, 不引入依赖)。
想用手改更舒服的 YAML 也可以: 把配置存成 config.yaml 并 `pip install pyyaml`,
本模块会自动识别后缀。缺 PyYAML 时会明确报错, 而不是静默读成空配置。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "device": {
        "serial": "",  # 留空 = 自动选第一台
        "adb_path": "",  # 留空 = 按 %ADB_PATH% → PATH → 常见目录 探测
        "package": "",  # 目标游戏包名; 留空则无法判断/拉起游戏
    },
    "control": {
        "humanize": True,
        "jitter": 2,
        "min_interval_ms": 0,
        "swipe_min_distance": 10,
        "swipe_duration_scale": 2.5,
    },
    "reference": {
        "width": 1920,
        "height": 1080,
    },
    "vision": {
        "enabled": True,
        "model": "models/Sonette_Vision.tflite",  # 相对路径以项目根为准
        "labels": "models/labels.txt",
        "conf_threshold": 0.4,
        "iou_threshold": 0.45,
    },
    "ocr": {
        "model": "models/Sonette_OCR.tflite",
        "keys": "models/keys.txt",
    },
    "app": {
        "default_state": "login",
        "login_timeout_s": 300,
        "wilderness_timeout_s": 300,
    },
    "wilderness": {
        "fish_well": True,
        "gather_factory": True,
        "deliver_orders": False,
    },
    "lang": "cn",  # 多语言架构: cn / en / jp / kr / tw
    "log": {
        "level": "INFO",
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """递归合并, override 覆盖 base。不修改入参。"""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """读取配置并与默认值合并。文件不存在时返回默认值。"""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)

    # utf-8-sig: Windows 记事本/PowerShell 保存的 UTF-8 文件常带 BOM, 带 BOM 会让 json 解析直接失败
    text = config_path.read_text(encoding="utf-8-sig")
    if config_path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - 环境相关
            raise RuntimeError(
                f"读取 {config_path.name} 需要 PyYAML: pip install pyyaml "
                f"(或改用 config.json)"
            ) from exc
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text or "{}")

    if not isinstance(data, dict):
        raise ValueError(f"配置文件格式错误, 顶层应为映射: {config_path}")
    return deep_merge(DEFAULT_CONFIG, data)
