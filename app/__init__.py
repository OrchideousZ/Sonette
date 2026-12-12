"""app 层 —— 状态机(业务)。

这里只放"怎么玩这个游戏"的逻辑, 具体截图/识别/点击能力由 service.Engine 提供。
"""

from app.registry import get_state, list_states, load_all, register
from app.state import State, StateError

__all__ = ["State", "StateError", "register", "get_state", "list_states", "load_all"]
