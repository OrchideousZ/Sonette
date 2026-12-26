""" *********************************************************************************
 * File:    state_login.py
 * Brief:   登录任务
 * Language:Python
 * Model:   Sonette
 * Version: Ver0.00
********************************************************************************* """
from __future__ import annotations

""" ************************************import*********************************** """
import time
from typing import Any
from app.registry import register
from app.state import State, StateError

""" ************************************macro************************************ """
# 主界面场景名
MAIN_MENU = "MAIN_MENU"
# 登录界面上的登录按钮标签
LOGIN_BUTTON = "System_btn_login"
# 弹窗的 priority 阈值
POPUP_PRIORITY = 10
# 默认登录超时(300秒)
DEFAULT_TIMEOUT_S = 300.0
# 无场景时的轮询间隔(0.5秒)
POLL_INTERVAL_S = 0.5


""" ************************************class************************************ """
""" *****************************************************
* Class Name:   LoginState
* Description:  登陆任务状态机
* Note:         继承State类，用于登录状态机任务
***************************************************** """
@register
class LoginState(State):
    # 注册表属性
    name = "login"
    description = "启动游戏并进入主界面"

    """ ***********************************************************
    * Function:    __init__
    * comment:     构造函数
    * input:       self-实例本身，engine-引擎对象，timeout_s
    * output:      null
    *********************************************************** """
    def __init__(self, engine, timeout_s: float | None = None) -> None:
        super().__init__(engine)
        app_cfg = self.engine.config.get("app", {})
        self.timeout_s = float(
            timeout_s
            if timeout_s is not None
            else app_cfg.get("login_timeout_s", DEFAULT_TIMEOUT_S)
        )
    # end of function "__init__"

    """ ***********************************************************
    * Function:    run
    * comment:     login主函数
    * input:       self-实例本身
    * output:      null
    *********************************************************** """
    def run(self) -> None:
        # 日志记录
        self.logger.info("开始登录任务")
        # 确保游戏窗口处于前台
        self._ensure_game_running()
        # 计算截止时间
        deadline = time.monotonic() + self.timeout_s
        # 记录上一次报告的场景名
        reported_scene: str | None = None

        # mainloop
        while not self.stopped and time.monotonic() < deadline:
            # 截一帧图，进行识别，然后匹配场景表
            _detections, scene = self.engine.scan()

            # 加载中, 或画面不在训练集里
            if scene is None:
                # 等待0.5s进入下一轮
                self.sleep(POLL_INTERVAL_S)
                continue

            # 场景变化了，打印一次场景日志
            if scene["name"] != reported_scene:
                self.logger.info("当前场景: %s", scene["name"])
                reported_scene = scene["name"]

            # 弹窗优先处理
            if int(scene.get("priority", 0)) >= POPUP_PRIORITY:
                self._handle_popup(scene)
                continue

            # 识别到登录按钮，点击登录按钮，然后等待4s
            if self.engine.click_label(LOGIN_BUTTON, sleep=4):
                continue

            # 识别到主界面场景，打印日志，任务完成
            if scene["name"] == MAIN_MENU:
                self.logger.info("检测到主界面, 登录成功")
                return

            # 上述均未命中，画面暂时无法处理
            self.sleep(POLL_INTERVAL_S)

        raise StateError(
            f"登录超时({self.timeout_s:.0f}s), 最后停留场景: {reported_scene or '未知'}"
        )
    # end of function "run"

    """ ***********************************************************
    * Function:    _ensure_game_running
    * comment:     确认游戏已启动
    * input:       self-实例本身
    * output:      null
    *********************************************************** """
    def _ensure_game_running(self) -> None:
        #游戏在前台就继续
        if self.engine.verify_game():
            self.logger.info("游戏已在运行")
            return
        # 游戏不在前台，拉起游戏
        # 拉不起来直接抛error
        self.logger.info("游戏不在前台, 正在启动...")
        if not self.engine.launch_game():
            raise StateError("游戏启动失败: 拉起后仍未进入前台")
    # end of function "_ensure_game_running"

    """ ***********************************************************
    * Function:    _handle_popup
    * comment:     弹窗处理
    * input:       self-实例本身
    * output:      null
    *********************************************************** """
    def _handle_popup(self, scene: dict[str, Any]) -> None:
        # 从场景定义里取动作类型
        action = scene.get("action")

        # 点击目标(各种按钮)
        if action == "click_target":
            # 取要点击的标签
            target = str(scene.get("target", ""))
            # 检到要点击的标签，任务成功
            if target:
                self.logger.info("弹窗 %s → 点击 %s", scene["name"], target)
                self.engine.click_label(target, sleep=1)
                return
            #没有检到目标标签，等待0.5s
            self.logger.warning("弹窗 %s 缺少 target, 忽略", scene["name"])
            self.sleep(POLL_INTERVAL_S)
            return

        # 点击位置(签到等界面，要点空白处)
        if action == "click_pos":
            # 默认点参考中心
            pos = scene.get("action_pos", (960, 540))
            self.logger.info("弹窗 %s → 点击参考坐标 %s", scene["name"], tuple(pos))
            # 有固定点击位置，点规定的位置
            self.engine.tap_ref(int(pos[0]), int(pos[1]))
            # 点击后等待1s
            self.sleep(1)
            return

        # 保险逻辑
        self.logger.warning("弹窗 %s 的 action=%r 不认识, 忽略", scene["name"], action)
        self.sleep(POLL_INTERVAL_S)
    # end of function "_handle_popup"
""" End of File - state_login.py """