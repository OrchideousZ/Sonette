"""登录状态机的单元测试(标准库 unittest, 用假 Engine 驱动)。

运行: python -m unittest discover -s tests -v

StateLogin 只依赖 Engine 的这几个方法: scan / click_label / tap_ref / sleep /
verify_game / launch_game / config。流程与 Sonette tasks/login.py 对齐,
所以用 FakeEngine 就能把整条流程跑完, 不需要真机、也不需要 YOLO 模型。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.state import StateError  # noqa: E402
from app.state_login import LOGIN_BUTTON, LoginState  # noqa: E402


def scene(name: str, priority: int = 0, **extra) -> dict:
    return {"name": name, "priority": priority, **extra}


def dets(*labels: str) -> list[dict]:
    """构造 Engine.scan 的 detections 形状。"""
    return [{"label": label, "conf": 0.99, "box": [0, 0, 1, 1], "center": (0, 0)} for label in labels]


class FakeEngine:
    """按脚本返回 (detections, scene) 的假引擎。"""

    def __init__(
        self,
        script: list[tuple[list, dict | None]],
        foreground: bool = True,
        starts_after_launch: bool = True,
        config: dict | None = None,
    ) -> None:
        self.config = config or {"app": {"login_timeout_s": 5}}
        self._script = script
        self._index = 0
        self._foreground = foreground
        self._starts_after_launch = starts_after_launch
        self.clicks: list[str] = []       # 只记录"真的点下去"的
        self.taps: list[tuple[int, int]] = []
        self.launched = 0
        self.scan_confs: list[float | None] = []
        self.sleeps: list[float] = []
        self._last_labels: set[str] = set()

    # ── Engine 接口 ──
    def scan(self, image=None, conf=None):
        self.scan_confs.append(conf)
        index = min(self._index, len(self._script) - 1)
        self._index += 1
        detections, current_scene = self._script[index]
        self._last_labels = {item["label"] for item in detections}
        return detections, current_scene

    def click_label(self, label, conf=None, sleep=0.5):
        """只有真的检出该标签才点击 —— 与真实 Engine 的语义一致。"""
        if label not in self._last_labels:
            return False
        self.clicks.append(label)
        return True

    def tap_ref(self, x, y):
        self.taps.append((int(x), int(y)))

    def sleep(self, seconds):
        self.sleeps.append(seconds)

    def verify_game(self):
        return self._foreground

    def launch_game(self):
        self.launched += 1
        if self._starts_after_launch:
            self._foreground = True
        return self._foreground


class LoginStateTest(unittest.TestCase):
    def test_already_at_main_menu(self) -> None:
        engine = FakeEngine([([], scene("MAIN_MENU"))])
        LoginState(engine).run()
        self.assertEqual(engine.clicks, [])
        self.assertEqual(engine.launched, 0)

    def test_click_login_then_reach_main_menu(self) -> None:
        engine = FakeEngine(
            [
                (dets(LOGIN_BUTTON), scene("LOGIN_MENU")),
                ([], None),  # 加载中
                ([], scene("MAIN_MENU")),
            ]
        )
        LoginState(engine).run()
        self.assertEqual(engine.clicks, [LOGIN_BUTTON])

    def test_scan_conf_is_low_enough_for_popups(self) -> None:
        """实测公告弹窗的关闭 X 只有 0.13, 扫描阈值必须低于它。"""
        from app.state_login import SCAN_CONF

        self.assertLess(SCAN_CONF, 0.14)
        engine = FakeEngine([([], scene("MAIN_MENU"))])
        LoginState(engine).run()
        self.assertEqual(engine.scan_confs[0], SCAN_CONF)

    def test_launch_when_not_foreground(self) -> None:
        engine = FakeEngine([([], scene("MAIN_MENU"))], foreground=False)
        LoginState(engine).run()
        self.assertEqual(engine.launched, 1)

    def test_launch_failure_raises(self) -> None:
        engine = FakeEngine([([], scene("MAIN_MENU"))], foreground=False, starts_after_launch=False)
        with self.assertRaises(StateError):
            LoginState(engine).run()

    def test_timeout_raises(self) -> None:
        engine = FakeEngine([(dets(LOGIN_BUTTON), scene("LOGIN_MENU"))])
        with self.assertRaises(StateError):
            LoginState(engine, timeout_s=0.05).run()

    def test_timeout_message_contains_scene(self) -> None:
        engine = FakeEngine([(dets(LOGIN_BUTTON), scene("LOGIN_MENU"))])
        with self.assertRaises(StateError) as ctx:
            LoginState(engine, timeout_s=0.05).run()
        self.assertIn("LOGIN_MENU", str(ctx.exception))

    def test_popup_click_target(self) -> None:
        engine = FakeEngine(
            [
                (
                    dets("System_btn_shut"),
                    scene("POPUP_CHECKIN", priority=10, action="click_target", target="System_btn_shut"),
                ),
                ([], scene("MAIN_MENU")),
            ]
        )
        LoginState(engine).run()
        self.assertEqual(engine.clicks, ["System_btn_shut"])

    def test_popup_click_pos(self) -> None:
        engine = FakeEngine(
            [
                ([], scene("POPUP_GET_ITEM", priority=10, action="click_pos", action_pos=[1800, 960])),
                ([], scene("MAIN_MENU")),
            ]
        )
        LoginState(engine).run()
        self.assertEqual(engine.taps, [(1800, 960)])

    def test_popup_takes_precedence_over_login_button(self) -> None:
        """同一帧既有登录按钮又有弹窗时, 先处理弹窗。"""
        engine = FakeEngine(
            [
                (
                    dets(LOGIN_BUTTON, "System_btn_shut"),
                    scene("POPUP_CHECKIN", priority=10, action="click_target", target="System_btn_shut"),
                ),
                ([], scene("MAIN_MENU")),
            ]
        )
        LoginState(engine).run()
        self.assertEqual(engine.clicks, ["System_btn_shut"])

    def test_unknown_action_does_not_crash(self) -> None:
        engine = FakeEngine(
            [
                ([], scene("WEIRD", priority=10, action="no_such_action")),
                ([], scene("MAIN_MENU")),
            ]
        )
        LoginState(engine).run()  # 不应该抛异常



if __name__ == "__main__":
    unittest.main()
