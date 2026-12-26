""" *********************************************************************************
 * File:    state.py
 * Brief:   状态定义
 * Language:Python
 * Model:   Sonette
 * Version: Ver0.00
********************************************************************************* """
from __future__ import annotations

""" ************************************import*********************************** """
import logging
from abc import ABC, abstractmethod
from typing import Any
from service.engine import Engine

POPUP_PRIORITY = 10


""" ************************************class************************************ """
""" *****************************************************
* Class Name:   StateError
* Description:  状态机异常，无法继续
* Note:         继承RuntimeError类，用于处理运行时异常
***************************************************** """
class StateError(RuntimeError):
    """
    null
    """
# end of class "StateError"

""" *****************************************************
* Class Name:   State
* Description:  业务状态骨架
* Note:         子类需要覆盖:
*                   name 状态名(唯一)
*                   description 一行说明, 用于 --list
*                   run() 状态机处理函数
***************************************************** """
class State(ABC):
    # 类属性默认值
    name: str = ""
    description: str = ""

    """ ***********************************************************
    * Function:    __init__
    * comment:     构造函数
    * input:       self-实例本身，engine-引擎对象
    * output:      null
    *********************************************************** """
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.logger = logging.getLogger(f"app.{self.name or type(self).__name__}")
        self._stopped = False
    # end of function "__init__"

    # 生命周期
    """ ***********************************************************
    * Function:    run
    * comment:     状态机主处理函数
    * input:       self-实例本身
    * output:      null
    * Note:        使用@abstractmethod修饰确保子类强制实现
    *********************************************************** """
    @abstractmethod
    def run(self) -> None:
        """状态机主处理函数。返回即表示该状态结束。"""
    # end of function "run"

    """ ***********************************************************
    * Function:    stop
    * comment:     请求停止
    * input:       self-实例本身
    * output:      null
    *********************************************************** """    
    def stop(self) -> None:
        """ 请求停止 """
        self._stopped = True
        self.logger.info("收到停止请求")
    # end of function "stop"

    """ ***********************************************************
    * Function:    stopped
    * comment:     状态读取
    * input:       self-实例本身
    * output:      true/false-是否已停止
    * Note:        使用@property修饰实现只读属性
    *********************************************************** """    
    @property
    def stopped(self) -> bool:
        return self._stopped
    # end of function "stopped"

    # 工具
    """ ***********************************************************
    * Function:    _ensure_game_running
    * comment:     确认游戏已启动
    * input:       self-实例本身
    * output:      null
    *********************************************************** """
    def _ensure_game_running(self) -> None:
        # 游戏在前台就继续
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
            if target:
                self.logger.info("弹窗 %s → 点击 %s", scene["name"], target)
                self.engine.click_label(target, sleep=1)
                return
            # 缺少目标，等待下一帧
            self.logger.warning("弹窗 %s 缺少 target, 忽略", scene["name"])
            self.sleep(0.5)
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
        self.sleep(0.5)
    # end of function "_handle_popup"

    """ ***********************************************************
    * Function:    sleep
    * comment:     等待特定的时间
    * input:       self-实例本身，seconds-等待的时间
    * output:      null
    *********************************************************** """
    def sleep(self, seconds: float) -> None:
        self.engine.sleep(seconds)
    # end of function "sleep"

    """ ***********************************************************
    * Function:    __repr__
    * comment:     显示类名（调试用）
    * input:       self-实例本身
    * output:      实例的调试表示
    *********************************************************** """
    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r}>"
    # end of function "__repr__"
# end of class "State"
