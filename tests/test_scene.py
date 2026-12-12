"""场景判定的单元测试(标准库 unittest)。

运行: python -m unittest discover -s tests -v

说明: 真实场景表目前只保留 LOGIN_MENU / MAIN_MENU(其余之后重做),
      所以 required_any / forbidden / priority 这些机制用合成定义单独测,
      不依赖 assets/ 里的数据 —— 这样后面补场景时不会把机制测试搞挂。
"""

from __future__ import annotations

import json
import shutil
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from service.scene import (  # noqa: E402
    PRIORITY_POPUP,
    SceneMatcher,
    load_scene_definitions,
    resolve_asset,
)


def detections(*labels: str) -> list[dict]:
    """把标签名包装成 Engine.scan 的输出形状。"""
    return [{"label": label, "conf": 0.99, "box": [0, 0, 1, 1], "center": (0, 0)} for label in labels]


MAIN_MENU_BUTTONS = (
    "System_btn_enter_wilderness",
    "System_btn_enter_reward",
    "System_btn_enter_pagelist",
    "System_btn_enter_mail",
    "System_btn_enter_jukebox",
)


class RealSceneTableTest(unittest.TestCase):
    """针对 assets/share/scene_defs.json 的当前内容(2 个场景)。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.matcher = SceneMatcher(load_scene_definitions())

    def test_current_scene_set(self) -> None:
        """登录所需的最小场景集: 登录页 + 主界面 + 公告弹窗(关闭按钮只有 0.13 置信度, 必须单独成场景)。"""
        self.assertEqual(
            set(self.matcher.scenes), {"LOGIN_MENU", "MAIN_MENU", "POPUP_ANNOUNCEMENT"}
        )

    def test_login_menu_hit(self) -> None:
        scene = self.matcher.match(detections("System_btn_login"))
        self.assertIsNotNone(scene)
        self.assertEqual(scene["name"], "LOGIN_MENU")
        self.assertEqual(scene["priority"], 0)

    def test_login_menu_miss(self) -> None:
        self.assertIsNone(self.matcher.match(detections("System_btn_back")))

    def test_main_menu_hit(self) -> None:
        """实测 4.1.0 的主界面: 荒野入口 + 任一次级入口即可。"""
        scene = self.matcher.match(
            detections("System_btn_enter_wilderness", "System_btn_enter_reward")
        )
        self.assertIsNotNone(scene)
        self.assertEqual(scene["name"], "MAIN_MENU")

    def test_main_menu_needs_secondary_entry(self) -> None:
        """只有荒野入口、没有任何次级入口 → 不认作主界面。"""
        self.assertIsNone(self.matcher.match(detections("System_btn_enter_wilderness")))

    def test_main_menu_forbids_login_button(self) -> None:
        """同时出现登录按钮时是标题页/登录页, 不能判成主界面。"""
        scene = self.matcher.match(
            detections("System_btn_enter_wilderness", "System_btn_enter_reward", "System_btn_login")
        )
        self.assertNotEqual(scene["name"] if scene else None, "MAIN_MENU")

    def test_validate_clean(self) -> None:
        """当前两个场景引用的标签都在 models/labels.txt 里。"""
        labels_path = PROJECT_ROOT / "models" / "labels.txt"
        if not labels_path.is_file():
            self.skipTest("models/labels.txt 不存在")
        labels = [
            line.strip()
            for line in labels_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        self.assertEqual(self.matcher.validate(labels), {})


class MechanismTest(unittest.TestCase):
    """用合成定义验证判定机制本身。"""

    def test_required_any(self) -> None:
        matcher = SceneMatcher(
            {"S": {"required_all": [], "required_any": [["a", "b"]], "forbidden": []}}
        )
        self.assertIsNotNone(matcher.match(detections("a")))
        self.assertIsNotNone(matcher.match(detections("b", "x")))
        self.assertIsNone(matcher.match(detections("x")))

    def test_required_any_multiple_groups(self) -> None:
        matcher = SceneMatcher(
            {"S": {"required_all": [], "required_any": [["a"], ["b"]], "forbidden": []}}
        )
        self.assertIsNotNone(matcher.match(detections("a", "b")))
        self.assertIsNone(matcher.match(detections("a")))  # 第二组没命中

    def test_forbidden(self) -> None:
        matcher = SceneMatcher(
            {"S": {"required_all": ["a"], "required_any": [], "forbidden": ["bad"]}}
        )
        self.assertIsNotNone(matcher.match(detections("a")))
        self.assertIsNone(matcher.match(detections("a", "bad")))

    def test_priority_wins(self) -> None:
        matcher = SceneMatcher(
            {
                "NORMAL": {"required_all": ["a"], "required_any": [], "forbidden": [], "priority": 0},
                "POPUP": {
                    "required_all": ["a"],
                    "required_any": [],
                    "forbidden": [],
                    "priority": PRIORITY_POPUP,
                    "action": "click_target",
                    "target": "a",
                },
            }
        )
        scene = matcher.match(detections("a"))
        self.assertEqual(scene["name"], "POPUP")
        self.assertEqual(scene["action"], "click_target")

    def test_empty_and_unknown(self) -> None:
        matcher = SceneMatcher({"S": {"required_all": ["a"], "required_any": [], "forbidden": []}})
        self.assertIsNone(matcher.match([]))
        self.assertIsNone(matcher.match(detections("zzz")))

    def test_validate_reports_missing(self) -> None:
        matcher = SceneMatcher(
            {"S": {"required_all": ["a", "ghost"], "required_any": [["b"]], "forbidden": ["x"]}}
        )
        missing = matcher.validate(["a", "b", "x"])
        self.assertEqual(missing, {"S": ["ghost"]})


class AssetResolutionTest(unittest.TestCase):
    def test_lang_falls_back_to_share(self) -> None:
        self.assertEqual(resolve_asset("jp").parent.name, "share")

    def test_lang_specific_wins(self) -> None:
        root = PROJECT_ROOT / "tests" / "_tmp_assets"
        shutil.rmtree(root, ignore_errors=True)
        self.addCleanup(shutil.rmtree, root, True)
        (root / "jp").mkdir(parents=True)
        (root / "jp" / "scene_defs.json").write_text(
            json.dumps({"X": {"required_all": [], "required_any": [], "forbidden": []}}),
            encoding="utf-8",
        )
        (root / "share").mkdir(parents=True)
        (root / "share" / "scene_defs.json").write_text("{}", encoding="utf-8")
        self.assertEqual(resolve_asset("jp", root).parent.name, "jp")


if __name__ == "__main__":
    unittest.main()
