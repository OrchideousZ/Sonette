"""状态基类。

app 层只有"状态机": 每个 State 负责一段完整的业务(登录、荒原、心相...),
它们之间不互相调用, 由 main 或未来的调度器决定顺序。

约束:
    · 只能通过 self.engine(service.Engine)与外界交互;
    · 不许 import service.hal / ctypes —— 那是越层;
    · 不许写死坐标换算 —— 传 _ref 或让 service 处理。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from service.engine import Engine


class StateError(RuntimeError):
    """状态机无法继续(超时 / 前置条件不满足 / 拉起失败)。

    main 会把它翻译成非 0 退出码, 而不是当成"完成了"。
    """


class State(ABC):
    """一个业务状态的骨架。

    子类需要覆盖:
        name        状态名(唯一, main --state 用它选择)
        description 一行说明, 用于 --list
        run()       状态机主体
    """

    name: str = ""
    description: str = ""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.logger = logging.getLogger(f"app.{self.name or type(self).__name__}")
        self._stopped = False

    # ── 生命周期 ────────────────────────────────────────────────

    @abstractmethod
    def run(self) -> None:
        """状态机主体。返回即表示该状态结束。"""

    def stop(self) -> None:
        """请求停止(供未来的 GUI / 信号处理调用)。"""
        self._stopped = True
        self.logger.info("收到停止请求")

    @property
    def stopped(self) -> bool:
        return self._stopped

    # ── 给子类用的小工具 ────────────────────────────────────────

    def sleep(self, seconds: float) -> None:
        self.engine.sleep(seconds)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r}>"
