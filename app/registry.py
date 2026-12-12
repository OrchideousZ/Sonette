"""状态注册表。

新增一个状态只需要:
    1. 在 app/ 下新建 state_xxx.py;
    2. 用 @register 装饰 State 子类, 并设置 name;
    3. 不需要改 main.py —— load_all() 会自动发现 state_*.py。
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.state import State

_PACKAGE_DIR = Path(__file__).resolve().parent
_STATES: dict[str, type["State"]] = {}


def register(state_class: type["State"]) -> type["State"]:
    """把状态类登记进注册表(装饰器)。"""
    name = getattr(state_class, "name", "")
    if not name:
        raise ValueError(f"{state_class.__name__} 必须定义 name")
    if name in _STATES and _STATES[name] is not state_class:
        raise ValueError(f"状态名重复: {name}")
    _STATES[name] = state_class
    return state_class


def get_state(name: str) -> type["State"]:
    if name not in _STATES:
        available = ", ".join(sorted(_STATES)) or "(空)"
        raise KeyError(f"未知状态: {name}; 可用: {available}")
    return _STATES[name]


def list_states() -> list[tuple[str, str]]:
    """[(name, description)], 按名字排序。"""
    return sorted((name, getattr(cls, "description", "")) for name, cls in _STATES.items())


def load_all() -> None:
    """导入 app/ 下所有 state_*.py, 触发 @register。"""
    for path in sorted(_PACKAGE_DIR.glob("state_*.py")):
        importlib.import_module(f"app.{path.stem}")
