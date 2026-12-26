"""Sonette 单行 OCR。按需复用 HAL 随附的 TFLite C 运行库和独立解释器。"""
from __future__ import annotations

import ctypes as ct
from contextlib import ExitStack
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from service.config import DEFAULT_CONFIG, PROJECT_ROOT
from service.hal import HalError, SONETTE_ERR_IO, SONETTE_ERR_STATE, _resolve_dll_path


def _runtime(path: Path):
    """声明运行库调用签名，句柄和缓冲区地址按指针宽度传递。"""
    lib = ct.CDLL(str(path))
    ptr, integer, size = ct.c_void_p, ct.c_int, ct.c_size_t

    def bind(name, result, *args):
        fn = getattr(lib, "TfLite" + name)
        fn.restype, fn.argtypes = result, args

    bind("ModelCreate", ptr, ptr, size)
    bind("ModelDelete", None, ptr)
    bind("InterpreterOptionsCreate", ptr)
    bind("InterpreterOptionsDelete", None, ptr)
    bind("InterpreterOptionsSetNumThreads", None, ptr, integer)
    bind("InterpreterCreate", ptr, ptr, ptr)
    bind("InterpreterDelete", None, ptr)
    bind("InterpreterAllocateTensors", integer, ptr)
    bind("InterpreterInvoke", integer, ptr)
    for side in ("Input", "Output"):
        bind(f"InterpreterGet{side}TensorCount", integer, ptr)
        bind(f"InterpreterGet{side}Tensor", ptr, ptr, integer)
    bind("TensorType", integer, ptr)
    bind("TensorNumDims", integer, ptr)
    bind("TensorDim", integer, ptr, integer)
    bind("TensorCopyFromBuffer", integer, ptr, ptr, size)
    bind("TensorCopyToBuffer", integer, ptr, ptr, size)
    return lib


class LineOCR:
    """识别单行 BGR 图像，按 CTC 规则合并相邻重复字符并去除空白类。"""

    def __init__(self, config: dict, dll_path=None):
        defaults = DEFAULT_CONFIG["ocr"]
        model = PROJECT_ROOT / config.get("model", defaults["model"])
        keys = PROJECT_ROOT / config.get("keys", defaults["keys"])
        self._lock = Lock()
        self._stack = ExitStack()
        try:
            self._lib = lib = _runtime(_resolve_dll_path(dll_path).resolve().with_name("tensorflowlite_c.dll"))
            # TfLiteModelCreate 借用字节缓冲区，必须保留至模型销毁。
            self._data = model.read_bytes()
            self._chars = [""] + keys.read_text(encoding="utf-8-sig").splitlines() + [" "]
        except (OSError, AttributeError, UnicodeError) as exc:
            raise HalError(SONETTE_ERR_IO, str(exc), "ocr.load") from exc

        with ExitStack() as resources:
            def own(kind, *args):
                handle = getattr(lib, "TfLite" + kind + "Create")(*args)
                if not handle:
                    raise HalError(SONETTE_ERR_STATE, f"{kind} 创建失败: {model}", "ocr.load")
                resources.callback(getattr(lib, "TfLite" + kind + "Delete"), handle)
                return handle

            handle = own("Model", self._data, len(self._data))
            options = own("InterpreterOptions")
            lib.TfLiteInterpreterOptionsSetNumThreads(options, 2)
            self._it = it = own("Interpreter", handle, options)
            if lib.TfLiteInterpreterAllocateTensors(it):
                raise HalError(SONETTE_ERR_STATE, f"张量分配失败: {model}", "ocr.load")
            if lib.TfLiteInterpreterGetInputTensorCount(it) != 1 or lib.TfLiteInterpreterGetOutputTensorCount(it) != 1:
                raise HalError(SONETTE_ERR_STATE, "需要单输入、单输出模型", "ocr.load")

            def shape(tensor):
                if not tensor or lib.TfLiteTensorType(tensor) != 1:  # kTfLiteFloat32
                    raise HalError(SONETTE_ERR_STATE, "OCR 需要 FLOAT32 输入输出", "ocr.load")
                return tuple(lib.TfLiteTensorDim(tensor, i) for i in range(lib.TfLiteTensorNumDims(tensor)))

            self._input = lib.TfLiteInterpreterGetInputTensor(it, 0)
            output = shape(lib.TfLiteInterpreterGetOutputTensor(it, 0))
            if shape(self._input) != (1, 48, 320, 3) or output != (1, 40, len(self._chars)):
                raise HalError(SONETTE_ERR_STATE, f"OCR 张量尺寸或字典不匹配: {model}, {keys}", "ocr.load")
            self._scores = np.empty(output[1:], dtype=np.float32)
            self._stack = resources.pop_all()

    def close(self):
        with self._lock:
            self._stack.close()
            self._it = None
            self._data = None

    def read(self, image, roi=None):
        """roi 为原图 (左, 上, 右, 下)，右下边界不含。无字符时返回空串和零置信度。"""
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("OCR 需要 uint8 BGR 图像")
        h, w = image.shape[:2]
        x1, y1, x2, y2 = (0, 0, w, h) if roi is None else roi
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"OCR 区域越界或为空: {roi}")
        width = min(320, max(1, round((x2-x1) * 48 / (y2-y1))))
        crop = Image.fromarray(image[y1:y2, x1:x2]).resize((width, 48), Image.Resampling.BILINEAR)
        frame = np.zeros((1, 48, 320, 3), dtype=np.float32)
        frame[0, :, :width] = np.asarray(crop, dtype=np.float32) / 127.5 - 1
        with self._lock:
            lib, it, scores = self._lib, self._it, self._scores
            if not it:
                raise HalError(SONETTE_ERR_STATE, "OCR 已关闭", "ocr.read")
            if lib.TfLiteTensorCopyFromBuffer(self._input, frame.ctypes.data, frame.nbytes):
                raise HalError(SONETTE_ERR_STATE, "输入复制失败", "ocr.read")
            if lib.TfLiteInterpreterInvoke(it):
                raise HalError(SONETTE_ERR_STATE, "OCR 推理失败", "ocr.read")
            output = lib.TfLiteInterpreterGetOutputTensor(it, 0)
            if not output or lib.TfLiteTensorCopyToBuffer(output, scores.ctypes.data, scores.nbytes):
                raise HalError(SONETTE_ERR_STATE, "输出复制失败", "ocr.read")
            if not np.isfinite(scores).all():
                raise HalError(SONETTE_ERR_STATE, "OCR 输出含非有限值", "ocr.read")
            ids = scores.argmax(axis=1)
            keep = np.flatnonzero((ids != 0) & np.r_[True, ids[1:] != ids[:-1]])
            text = "".join(self._chars[i] for i in ids[keep])
            conf = float(scores[keep, ids[keep]].mean()) if keep.size else 0.0
        return dict(label="ocr_line", source="ocr", text=text, conf=conf, box=[x1, y1, x2, y2],
                    center=((x1+x2)//2, (y1+y2)//2))
