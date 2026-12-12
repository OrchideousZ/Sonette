"""登录状态: 把游戏带到主界面。

流程与 Sonette 的 tasks/login.py 保持一致:
    1. verify_game() 判断游戏是否在前台; 不在就 launch_game() 拉起, 失败直接终止;
    2. 循环:
         · 弹窗(priority >= 10) → 按场景里的 action 处理掉;
         · 只要能检出 System_btn_login 就点它(不依赖场景名, 比走场景更稳);
         · 命中 MAIN_MENU → 完成;
         · 其余(加载中 / 画面不认识) → 等 0.5s;
    3. 超时抛 StateError, 不静默通过。

与 Sonette 的唯一差别: 坐标换算已经在 HAL 里做掉, 这里不出现任何 scale/ratio。
"""

from __future__ import annotations

import time
from typing import Any

from app.registry import register
from app.state import State, StateError

#: 场景名(与 assets/share/scene_defs.json 一致)
MAIN_MENU = "MAIN_MENU"

#: 登录界面上的登录按钮标签
LOGIN_BUTTON = "System_btn_login"

#: 弹窗的 priority 阈值(与 service/scene.py 的 PRIORITY_POPUP 一致)
POPUP_PRIORITY = 10

#: 扫描时的置信度阈值。
#: Sonette 用的 0.6 在实测里太高: 标题页 START(System_btn_login) 有 0.97,
#: 但公告弹窗右上角的关闭 X(System_btn_shut) 只有 0.13 —— 阈值 0.6 会直接漏掉, 登录就卡在弹窗上。
#: 这里降到 0.10, 等模型重训后再调回。
SCAN_CONF = 0.10

#: 默认登录超时(秒)
DEFAULT_TIMEOUT_S = 300.0

#: 无场景时的轮询间隔
POLL_INTERVAL_S = 0.5


@register
class LoginState(State):
    name = "login"
    description = "启动游戏并进入主界面"

    def __init__(self, engine, timeout_s: float | None = None) -> None:
        super().__init__(engine)
        app_cfg = self.engine.config.get("app", {})
        self.timeout_s = float(
            timeout_s if timeout_s is not None else app_cfg.get("login_timeout_s", DEFAULT_TIMEOUT_S)
        )

    # ── 主流程 ──────────────────────────────────────────────────

    def run(self) -> None:
        self.logger.info("开始登录任务")
        self._ensure_game_running()

        deadline = time.monotonic() + self.timeout_s
        reported_scene: str | None = None

        while not self.stopped and time.monotonic() < deadline:
            _detections, scene = self.engine.scan(conf=SCAN_CONF)

            if scene is None:
                # 加载中, 或画面不在训练集里(那种情况只能靠补训练数据解决)
                self.sleep(POLL_INTERVAL_S)
                continue

            if scene["name"] != reported_scene:
                self.logger.info("当前场景: %s", scene["name"])
                reported_scene = scene["name"]

            # 弹窗优先
            if int(scene.get("priority", 0)) >= POPUP_PRIORITY:
                self._handle_popup(scene)
                continue

            # 能检出登录按钮就点(顺序与 Sonette 一致: 先点登录, 再判主界面)
            if self.engine.click_label(LOGIN_BUTTON, sleep=4):
                continue

            if scene["name"] == MAIN_MENU:
                self.logger.info("检测到主界面, 登录成功")
                return

            self.sleep(POLL_INTERVAL_S)

        raise StateError(
            f"登录超时({self.timeout_s:.0f}s), 最后停留场景: {reported_scene or '未知'}"
        )

    # ── 前置条件 ────────────────────────────────────────────────

    def _ensure_game_running(self) -> None:
        """游戏在前台就继续; 不在就拉起, 拉不起来直接失败。"""
        if self.engine.verify_game():
            self.logger.info("游戏已在运行")
            return

        self.logger.info("游戏不在前台, 正在启动...")
        if not self.engine.launch_game():
            raise StateError("游戏启动失败: 拉起后仍未进入前台")

    # ── 弹窗 ────────────────────────────────────────────────────

    def _handle_popup(self, scene: dict[str, Any]) -> None:
        """按场景定义里的 action 处理弹窗。

        当前场景表里只有 LOGIN_MENU / MAIN_MENU, 还没有弹窗; 这段逻辑是给补回弹窗定义时直接用的,
        所以照 Sonette 的两种 action 形态实现好。
        """
        action = scene.get("action")

        if action == "click_target":
            target = str(scene.get("target", ""))
            if target:
                self.logger.info("弹窗 %s → 点击 %s", scene["name"], target)
                self.engine.click_label(target, sleep=1)
                return
            self.logger.warning("弹窗 %s 缺少 target, 忽略", scene["name"])
            self.sleep(POLL_INTERVAL_S)
            return

        if action == "click_pos":
            pos = scene.get("action_pos", (960, 540))
            self.logger.info("弹窗 %s → 点击参考坐标 %s", scene["name"], tuple(pos))
            self.engine.tap_ref(int(pos[0]), int(pos[1]))
            self.sleep(1)
            return

        self.logger.warning("弹窗 %s 的 action=%r 不认识, 忽略", scene["name"], action)
        self.sleep(POLL_INTERVAL_S)
