"""service 层门面 —— app 层唯一允许依赖的入口。

职责边界:
    · 持有 HAL 控制器, 把它翻译成"游戏语义友好"的接口(tap_box / swipe / ...);
    · 统一异常、日志、配置;
    · 统一截图、区域识别、YOLO 检测和场景判断,
      让 app 层面对的是 "engine.scan()" 而不是一堆 ctypes 调用。

不在本层做的事:
    · 不写任何任务流程(app 的职责);
    · 坐标映射由 HAL 和 Recognizer 封装;
    · 不认识具体按钮名(assets 的职责)。
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from service.hal import Control, HalError, hal_version
from service.scene import SceneMatcher, load_scene_definitions
from service.vision import Vision
from service.ocr import LineOCR
from service.labels import canonical
from service.recognition import Recognizer

logger = logging.getLogger("service.engine")


class Engine:
    """设备与识别能力的门面。

    用法::

        with Engine(config) as engine:
            engine.tap_box(600, 300, 700, 400)
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        dll_path: str | None = None,
    ) -> None:
        self.config: dict[str, Any] = config or {}
        device_cfg = self.config.get("device", {})
        control_cfg = self.config.get("control", {})
        reference_cfg = self.config.get("reference", {})
        self._package = str(device_cfg.get("package", ""))

        # 最近一帧的结果, 供 click_label 之类的便捷方法复用
        self._last_detections: list[dict[str, Any]] = []
        self._last_scene: dict[str, Any] | None = None

        logger.info("HAL 版本: %s", hal_version(dll_path))

        self._control = Control(
            serial=str(device_cfg.get("serial", "")),
            adb_path=str(device_cfg.get("adb_path", "")),
            dll_path=dll_path,
        )
        logger.info("已连接设备: %s (%dx%d)", self._control.serial, *self._control.resolution)

        self._control.set_reference(
            int(reference_cfg.get("width", 1920)),
            int(reference_cfg.get("height", 1080)),
        )
        self._control.set_humanize(
            bool(control_cfg.get("humanize", True)),
            int(control_cfg.get("jitter", 2)),
        )
        self._control.set_min_interval(int(control_cfg.get("min_interval_ms", 0)))
        self._control.set_swipe_min_distance(int(control_cfg.get("swipe_min_distance", 10)))
        self._control.set_swipe_duration_scale(
            float(control_cfg.get("swipe_duration_scale", 2.5))
        )

        # 视觉模块按需加载: 只用点击/滑动的场景不必付模型的加载代价
        vision_cfg = self.config.get("vision", {})
        self._vision_enabled = bool(vision_cfg.get("enabled", True))
        self._vision_model = vision_cfg.get("model")
        self._vision_labels = vision_cfg.get("labels")
        self._vision_conf = float(vision_cfg.get("conf_threshold", 0.4))
        self._vision_iou = float(vision_cfg.get("iou_threshold", 0.45))
        self._vision: Vision | None = None
        self._ocr: LineOCR | None = None

        # 场景判定: 定义来自 assets/, 同样按需加载
        self._lang = str(self.config.get("lang", "cn"))
        self._assets_root = self.config.get("assets", {}).get("root")
        self._matcher: SceneMatcher | None = None
        self._dll_path = dll_path
        self._recognizer = Recognizer(self._lang, self._assets_root, dll_path)

    # ── 生命周期 ────────────────────────────────────────────────

    def close(self) -> None:
        if self._ocr is not None:
            self._ocr.close()
            self._ocr = None
        if self._vision is not None:
            self._vision.close()
            self._vision = None
        self._control.close()

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()

    # ── 设备信息 ────────────────────────────────────────────────

    @property
    def serial(self) -> str:
        return self._control.serial

    @property
    def resolution(self) -> tuple[int, int]:
        return self._control.resolution

    # ── 输入动作(任务层只调这些) ────────────────────────────────

    def tap(self, x: int, y: int) -> None:
        """点击设备像素坐标。"""
        self._control.tap(x, y)

    def tap_box(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """点击一个框(内部取中心 60% 随机点), 语义同 Sonette 的 Engine.click(box)。"""
        self._control.tap_box(x1, y1, x2, y2)

    def tap_ref(self, x: int, y: int) -> None:
        """点击参考坐标(1920x1080)。"""
        self._control.tap_ref(x, y)

    def tap_box_ref(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """点击参考坐标下的框。"""
        self._control.tap_box_ref(x1, y1, x2, y2)

    def long_press(self, x: int, y: int, duration_ms: int = 800) -> None:
        self._control.long_press(x, y, duration_ms)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        """设备像素坐标下的滑动。"""
        self._control.swipe(x1, y1, x2, y2, duration_ms)

    def swipe_ref(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        """参考坐标下的滑动。"""
        self._control.swipe_ref(x1, y1, x2, y2, duration_ms)

    # ── 截图 ────────────────────────────────────────────────────

    def set_screencap_method(self, method: int) -> None:
        """选择截图通道(HAL 支持 AUTO / PNG / RAW / NEMU 四种, 见 service.hal)。"""
        self._control.set_screencap_method(method)

    @property
    def screencap_method(self) -> int:
        """当前实际使用的截图通道号。"""
        return self._control.screencap_method

    @property
    def screencap_cost_ms(self) -> int:
        """上次截图耗时(毫秒)。"""
        return self._control.screencap_cost_ms

    def screencap(self) -> np.ndarray:
        """截一帧, 返回 (H, W, 3) uint8 BGR 数组。

        数组由 HAL 的字节缓冲构造(np.frombuffer 零拷贝), 因此是只读视图;
        需要可写副本时自行 .copy()。
        """
        data, width, height = self._control.screencap()
        return np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)

    # ── 识别 ────────────────────────────────────────────────────

    def ocr_line(self, image: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> dict:
        """在给定帧的原像素区域内识别单行文字，不触发截图或替换扫描缓存。"""
        if self._ocr is None:
            self._ocr = LineOCR(self.config.get("ocr", {}), self._dll_path)
        return self._ocr.read(image, roi)

    @property
    def vision(self) -> Vision:
        """惰性加载视觉模块: 第一次访问时才读模型(几十 MB, 有明显启动开销)。"""
        if self._vision is None:
            if not self._vision_enabled:
                raise HalError(-7, "视觉模块在配置里被禁用(vision.enabled=false)", "vision")
            logger.info("加载 YOLO 模型...")
            self._vision = Vision(
                dll_path=self._dll_path,
                model_path=self._vision_model,
                labels_path=self._vision_labels,
                conf_threshold=self._vision_conf,
                iou_threshold=self._vision_iou,
            )
            logger.info(
                "YOLO 已加载: 输入 %dx%d, %d 个类别",
                self._vision.input_width,
                self._vision.input_height,
                self._vision.label_count,
            )
        return self._vision

    @property
    def labels(self) -> list[str]:
        """YOLO 的类别名列表。"""
        return [canonical(n) for n in self.vision.labels]

    @property
    def matcher(self) -> SceneMatcher:
        """场景匹配器(惰性加载 assets/ 下的场景定义)。"""
        if self._matcher is None:
            definitions = load_scene_definitions(self._lang, self._assets_root)
            self._matcher = SceneMatcher(definitions)
            logger.info("场景定义已加载: %d 个场景", len(self._matcher.scenes))

            # 定义里引用、但识别器不提供的名字 —— 相关场景会永远匹配不上, 必须报出来
            if self._vision is not None:
                missing = self._matcher.validate([*self.labels, *self._recognizer.rules])
                for scene_name, absent in missing.items():
                    logger.warning("场景 %s 引用了不存在的标签: %s", scene_name, ", ".join(absent))
        return self._matcher

    def find_all(self, label: str, image: np.ndarray | None = None, conf: float | None = None) -> list[dict]:
        """查询一个目标，接受旧标签。局部规则不需要加载模型，也不覆盖上次 scan。"""
        name = canonical(label)
        frame = self.screencap() if image is None else image
        vision = self.vision if self._vision_enabled and name not in self._recognizer.rules else None
        return self._recognizer.scan(frame, vision, conf, targets=[name])

    def find(self, label: str, image: np.ndarray | None = None, conf: float | None = None) -> dict | None:
        return max(self.find_all(label, image, conf), key=lambda d: d["conf"], default=None)

    def appear(self, label: str, image: np.ndarray | None = None, conf: float | None = None) -> bool:
        return self.find(label, image, conf) is not None

    def appear_then_click(self, label: str, conf: float | None = None, sleep: float = 0.5) -> bool:
        hit = self.find(label, conf=conf)
        if not hit:
            return False
        self.tap_box(*hit["box"])
        if sleep:
            self.sleep(sleep)
        return True

    def scan(
        self, image: np.ndarray | None = None, conf: float | None = None
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """同帧混合识别。conf 仅覆盖 YOLO 阈值，局部规则使用各自阈值。"""
        frame = self.screencap() if image is None else image
        detections = self._recognizer.scan(frame, self.vision if self._vision_enabled else None, conf)
        scene = self.matcher.match(detections)
        if scene is not None:
            detections.extend(self._recognizer.scene_values(frame, scene["name"], self.ocr_line))
        for hit in detections:
            logger.debug("%s %s %.3f %s", hit["source"], hit["label"], hit["conf"], hit["box"])
        self._last_detections = detections
        self._last_scene = scene
        if scene is not None:
            logger.debug("场景: %s (priority=%s)", scene["name"], scene.get("priority", 0))
        return detections, scene

    @property
    def detections(self) -> list[dict[str, Any]]:
        """最近一次 scan 的检测结果。"""
        return self._last_detections

    @property
    def current_scene(self) -> dict[str, Any] | None:
        """最近一次 scan 命中的场景(没有则 None)。"""
        return self._last_scene

    def click_label(self, label: str, conf: float | None = None, sleep: float = 0.5) -> bool:
        """在最近一次 scan 的结果里找 label 并点击它的框。

        语义同 Sonette 的 Engine.click_label: 找不到返回 False, 不抛异常。
        """
        label = canonical(label)
        for item in self._last_detections:
            if item["label"] != label:
                continue
            if conf is not None and item["conf"] < conf:
                continue
            self.tap_box(*item["box"])
            if sleep:
                self.sleep(sleep)
            return True
        return False

    # ── 应用启停 ────────────────────────────────────────────────

    @property
    def package(self) -> str:
        """目标游戏包名(来自配置 device.package)。"""
        return self._package

    def is_app_running(self) -> bool:
        """目标游戏进程是否在跑。"""
        if not self._package:
            raise HalError(-1, "未配置 device.package, 无法判断游戏是否运行", "is_app_running")
        return self._control.is_app_running(self._package)

    def is_app_foreground(self) -> bool:
        """目标游戏是否在前台。"""
        if not self._package:
            raise HalError(-1, "未配置 device.package, 无法判断游戏是否在前台", "is_app_foreground")
        return self._control.is_app_foreground(self._package)

    def verify_game(self) -> bool:
        """确认游戏在前台(语义同 Sonette 的 Engine.verify_game)。

        未配置包名时返回 True 并告警 —— 与 Sonette 一致, 避免把"没配包名"当成"游戏没起来"。
        """
        if not self._package:
            logger.warning("未配置 device.package, 跳过游戏验证")
            return True
        return self.is_app_foreground()

    def launch_app(self) -> None:
        """拉起游戏(已在运行时相当于切到前台)。"""
        if not self._package:
            raise HalError(-1, "未配置 device.package, 无法拉起游戏", "launch_app")
        logger.info("拉起游戏: %s", self._package)
        self._control.launch_app(self._package)

    def launch_game(self, wait_s: float = 5.0) -> bool:
        """拉起游戏并复查是否到了前台(语义同 Sonette 的 Engine.launch_game)。"""
        self.launch_app()
        self.sleep(wait_s)
        return self.verify_game()

    def sleep(self, seconds: float) -> None:
        """等待。放在 Engine 里, 是为了将来能统一做"等待期间持续截图/截图节流"。"""
        import time

        time.sleep(seconds)


__all__ = ["Engine", "HalError"]
