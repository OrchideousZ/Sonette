"""视觉模块的 ctypes 绑定 —— YOLO 目标检测。

与 HAL 的分工:
    · HAL 负责 TFLite 推理、预处理、NMS, 并把框从模型输入坐标系(如 320x320)
      换算回传入帧的坐标系 —— 所以这里拿到的框可以直接用于点击;
    · 本文件只做句柄管理与 numpy 数据搬运。

依赖 HAL/bin/tensorflowlite_c.dll(与 sonette_control.dll 同目录)。
"""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path

import numpy as np

from service.config import DEFAULT_CONFIG
from service.hal import PROJECT_ROOT, SONETTE_ERR_STATE, SONETTE_OK, HalError, _library, _resolve_dll_path

DEFAULT_MODEL_PATH = PROJECT_ROOT / DEFAULT_CONFIG["vision"]["model"]
DEFAULT_LABELS_PATH = PROJECT_ROOT / "models" / "labels.txt"

#: 单帧最多接收的框数; 超出的会被 HAL 截断
MAX_DETECTIONS = 64


def _resolve_asset(path: str | Path | None, default: Path) -> str:
    """配置里的模型/标签路径可能是相对路径, 统一按项目根解析(HAL 侧按 cwd 解析会踩坑)。"""
    if path is None:
        return str(default)
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return str(candidate)


class Vision:
    """一个已加载的 YOLO 模型实例。

    用法::

        with Vision() as vision:                 # 用 models/ 下的默认模型
            boxes = vision.detect(frame)         # frame: (H,W,3) uint8 BGR
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        labels_path: str | Path | None = None,
        dll_path: str | Path | None = None,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._thresholds = (0.4, 0.45)
        self._lib = _library(_resolve_dll_path(dll_path))
        self._labels: list[str] | None = None

        model = _resolve_asset(model_path, DEFAULT_MODEL_PATH)
        labels = _resolve_asset(labels_path, DEFAULT_LABELS_PATH)

        self._handle = self._lib.dll.pgHAL_Create_Vision(model.encode("utf-8"), labels.encode("utf-8"))
        if not self._handle:
            raise HalError(SONETTE_ERR_STATE, "pgHAL_Create_Vision 返回空句柄(内存不足?)", "create")

        status = self._lib.dll.s32gHAL_Vision_GetLastStatus(self._handle)
        if status != SONETTE_OK:
            message = self._last_error()
            self._destroy()
            raise HalError(status, message, "create")

        if conf_threshold is not None or iou_threshold is not None:
            self.set_threshold(
                0.4 if conf_threshold is None else conf_threshold,
                0.45 if iou_threshold is None else iou_threshold,
            )

    # ── 生命周期 ────────────────────────────────────────────────

    def _destroy(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            self._lib.dll.vgHAL_Destroy_Vision(handle)

    def close(self) -> None:
        self._destroy()

    def __enter__(self) -> "Vision":
        return self

    def __exit__(self, *_exc_info) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self._destroy()
        except Exception:  # noqa: BLE001 - 析构不允许抛异常
            pass

    @property
    def is_open(self) -> bool:
        return bool(self._handle)

    # ── 内部 ────────────────────────────────────────────────────

    def _require_handle(self) -> int:
        if not self._handle:
            raise HalError(SONETTE_ERR_STATE, "视觉模块已关闭", "call")
        return self._handle

    def _last_error(self) -> str:
        raw = self._lib.dll.strgHAL_Vision_GetLastError(self._handle)
        return raw.decode("utf-8", "replace") if raw else ""

    # ── 模型信息 ────────────────────────────────────────────────

    @property
    def input_width(self) -> int:
        return self._lib.dll.s32gHAL_Vision_GetInputWidth(self._require_handle())

    @property
    def input_height(self) -> int:
        return self._lib.dll.s32gHAL_Vision_GetInputHeight(self._require_handle())

    @property
    def label_count(self) -> int:
        return self._lib.dll.s32gHAL_Vision_GetLabelCount(self._require_handle())

    @property
    def labels(self) -> list[str]:
        """类别名列表, 下标即 cls_id。"""
        if self._labels is None:
            handle = self._require_handle()
            labels: list[str] = []
            for index in range(self.label_count):
                raw = self._lib.dll.strgHAL_Vision_GetLabel(handle, index)
                labels.append(raw.decode("utf-8", "replace") if raw else "")
            self._labels = labels
        return self._labels

    def label(self, cls_id: int) -> str:
        labels = self.labels
        if 0 <= cls_id < len(labels):
            return labels[cls_id]
        return f"class_{cls_id}"

    # ── 配置 ────────────────────────────────────────────────────

    def set_threshold(self, conf: float = 0.4, iou: float = 0.45) -> None:
        """置信度阈值与 NMS 的 IoU 阈值。"""
        if not (0 <= conf <= 1 and 0 <= iou <= 1):
            raise ValueError("置信度和 IoU 必须在 [0,1]")
        with self._lock:
            code = self._lib.dll.s32gHAL_Vision_SetThreshold(self._require_handle(), conf, iou)
            if code != SONETTE_OK:
                raise HalError(code, self._last_error(), "s32gHAL_Vision_SetThreshold")
            self._thresholds = (conf, iou)

    def detect(self, frame: np.ndarray, conf: float | None = None) -> np.ndarray:
        """在 HAL 过滤前应用本帧阈值，结束后恢复实例设置。"""
        with self._lock:
            previous = self._thresholds
            if conf is None or conf == previous[0]:
                return self._detect(frame)
            self.set_threshold(conf, previous[1])
            try:
                return self._detect(frame)
            finally:
                self.set_threshold(*previous)

    def _detect(self, frame: np.ndarray) -> np.ndarray:
        """对一帧 BGR 图像做检测。

        Args:
            frame: (H, W, 3) uint8 的 BGR 数组(任意分辨率, HAL 内部缩放到模型输入尺寸)。

        Returns:
            (N, 6) float32, 每行 [x1, y1, x2, y2, conf, cls_id];
            坐标已换算回 frame 的像素坐标系。N 可能为 0。
        """
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"frame 必须是 (H, W, 3), 收到 {frame.shape}")

        contiguous = np.ascontiguousarray(frame, dtype=np.uint8)
        height, width = int(contiguous.shape[0]), int(contiguous.shape[1])

        boxes = np.zeros((MAX_DETECTIONS, 6), dtype=np.float32)
        count = ctypes.c_int(0)
        code = self._lib.dll.s32gHAL_Vision_Detect(
            self._require_handle(),
            contiguous.ctypes.data_as(ctypes.c_void_p),
            width,
            height,
            boxes.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            MAX_DETECTIONS,
            ctypes.byref(count),
        )
        if code != SONETTE_OK:
            raise HalError(code, self._last_error(), "s32gHAL_Vision_Detect")
        return boxes[: count.value].copy()


__all__ = ["Vision", "MAX_DETECTIONS", "DEFAULT_MODEL_PATH", "DEFAULT_LABELS_PATH"]
