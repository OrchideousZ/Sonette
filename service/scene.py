"""场景判定 —— 从 Sonette 的 core/scene_matcher.py 迁入。

判定逻辑原样保留: 用混合识别结果做集合运算, 一次匹配同时覆盖"我在哪个界面"和"有没有弹窗"。

    required_all  必须全部出现
    required_any  每组至少命中一个(组内是或的关系)
    forbidden     绝对不能出现
    priority      匹配顺序, 高优先级先匹配(弹窗 = 10, 普通场景 = 0)

与 Sonette 的差异:
    · 定义从 core/constants.py 的硬编码搬到 assets/ 下的 JSON(数据化, 每 42 天只改数据);
    · 多语言解析顺序 assets/<lang>/ → assets/share/ → assets/cn/;
    · 构造时把 list 预转成 frozenset, 匹配时不再重复转换;
    · 新增 validate(), 把"场景里引用了但 识别标签里没有"的名字报出来。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from service.labels import canonical
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSETS_ROOT = PROJECT_ROOT / "assets"
SCENE_DEFS_FILENAME = "scene_defs.json"

PRIORITY_POPUP = 10

logger = logging.getLogger("service.scene")

#: 参与集合运算的字段, 其余字段(priority/action/target/...)原样透传给上层
_MATCH_KEYS = ("required_all", "required_any", "forbidden")


def resolve_asset(lang: str, assets_root: str | Path | None = None) -> Path:
    """按 assets/<lang>/ → assets/share/ → assets/cn/ 的顺序找场景定义文件。

    这是架构文档里"多语言资源解析"的第一处落地: 语言相关的放各自目录,
    语言无关的放 share/, cn 作最终兜底。
    """
    root = Path(assets_root) if assets_root is not None else DEFAULT_ASSETS_ROOT
    for candidate in (
        root / lang / SCENE_DEFS_FILENAME,
        root / "share" / SCENE_DEFS_FILENAME,
        root / "cn" / SCENE_DEFS_FILENAME,
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"找不到场景定义: 已尝试 {root / lang}、{root / 'share'}、{root / 'cn'} 下的 {SCENE_DEFS_FILENAME}"
    )


def load_scene_definitions(lang: str = "cn", assets_root: str | Path | None = None) -> dict[str, dict]:
    """读取并校验场景定义文件。"""
    path = resolve_asset(lang, assets_root)
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"场景定义格式错误(顶层应为非空对象): {path}")

    for name, rule in data.items():
        if not isinstance(rule, dict):
            raise ValueError(f"场景 {name} 的定义不是对象: {path}")
        for key in _MATCH_KEYS:
            if key in rule and not isinstance(rule[key], list):
                raise ValueError(f"场景 {name} 的 {key} 必须是数组: {path}")
        if "required_any" in rule:
            for group in rule["required_any"]:
                if not isinstance(group, list):
                    raise ValueError(f"场景 {name} 的 required_any 每组必须是数组: {path}")
    logger.debug("场景定义已加载: %s (%d 个场景)", path, len(data))
    return data


class SceneMatcher:
    """集合运算式的场景匹配器。

    用法::

        matcher = SceneMatcher(load_scene_definitions())
        scene = matcher.match([{'label': 'System_btn_login'}, ...])
        # {'name': 'LOGIN_MENU', 'priority': 0, ...} 或 None
    """

    def __init__(self, definitions: dict[str, dict]) -> None:
        self._scenes: list[tuple[str, dict[str, Any]]] = []
        for name, rule in definitions.items():
            normalized: dict[str, Any] = {
                "name": name,
                "required_all": frozenset(map(canonical, rule.get("required_all", ()))),
                "required_any": tuple(frozenset(map(canonical, group)) for group in rule.get("required_any", ())),
                "forbidden": frozenset(map(canonical, rule.get("forbidden", ()))),
                "priority": int(rule.get("priority", 0)),
            }
            for key, value in rule.items():
                if key not in _MATCH_KEYS and key != "priority":
                    normalized[key] = value
            self._scenes.append((name, normalized))

        # 高优先级先匹配; sorted 是稳定的, 同优先级保持 JSON 里的顺序
        self._scenes.sort(key=lambda item: item[1]["priority"], reverse=True)

    # ── 匹配 ────────────────────────────────────────────────────

    def match(self, detections: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
        """按当前画面的检出标签判定场景。

        Args:
            detections: [{'label': str, ...}, ...](Engine.scan 的输出即可)

        Returns:
            命中的场景 dict(含 name / priority / 以及定义里的 action 等字段); 无命中返回 None。
        """
        labels = {canonical(item["label"]) for item in detections}
        if not labels:
            return None

        for _name, rule in self._scenes:
            required_all = rule["required_all"]
            if required_all and not required_all <= labels:
                continue

            if any(not (group & labels) for group in rule["required_any"]):
                continue

            forbidden = rule["forbidden"]
            if forbidden and (forbidden & labels):
                continue

            return dict(rule)

        return None

    # ── 自检 ────────────────────────────────────────────────────

    @property
    def scenes(self) -> list[str]:
        """所有场景名, 按匹配顺序排列。"""
        return [name for name, _rule in self._scenes]

    def referenced_labels(self) -> set[str]:
        """定义里引用到的全部标签名。"""
        labels: set[str] = set()
        for _name, rule in self._scenes:
            labels |= set(rule["required_all"])
            labels |= set(rule["forbidden"])
            for group in rule["required_any"]:
                labels |= set(group)
        return labels

    def validate(self, available_labels: Iterable[str]) -> dict[str, list[str]]:
        """检查定义引用的标签是否都在 识别标签表里。

        返回 {场景名: [缺失的标签]}；空字典表示全部一致。
        这类不一致不会让匹配立刻失败, 但会让对应场景永远匹配不上 —— 所以要显式报出来。
        """
        available = set(map(canonical, available_labels))
        missing: dict[str, list[str]] = {}
        for name, rule in self._scenes:
            used = set(rule["required_all"]) | set(rule["forbidden"])
            for group in rule["required_any"]:
                used |= set(group)
            absent = sorted(used - available)
            if absent:
                missing[name] = absent
        return missing


__all__ = [
    "SceneMatcher",
    "load_scene_definitions",
    "resolve_asset",
    "PRIORITY_POPUP",
    "DEFAULT_ASSETS_ROOT",
]
