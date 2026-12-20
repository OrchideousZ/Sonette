"""service 层 —— app 与 HAL 之间的中间层。

对外只暴露 Engine(门面)、配置加载与视觉模块, HAL 的细节(ctypes/handle/错误码)不越过这一层。
"""

from service.config import DEFAULT_CONFIG, load_config
from service.engine import Engine
from service.recognition import Recognizer
from service.hal import Control, HalError
from service.scene import SceneMatcher, load_scene_definitions
from service.vision import Vision

__all__ = [
    "Engine",
    "Recognizer",
    "Control",
    "Vision",
    "SceneMatcher",
    "HalError",
    "load_scene_definitions",
    "load_config",
    "DEFAULT_CONFIG",
]
