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
from service.engine import Engine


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