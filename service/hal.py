"""HAL 的 ctypes 绑定。

本文件是**全工程唯一**加载 sonette_control.dll 的地方。
service 层之上的任何代码都不应该直接 import ctypes, 也不应该碰 handle。

约定(与 HAL/interface.h 一一对应):
    · 每个动作成功返回 0, 失败返回负数; 这里统一翻译成 HalError 抛出。
    · 坐标 _px = 设备像素, _ref = 1920x1080 参考系(由 HAL 换算)。
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DLL_PATH = PROJECT_ROOT / "HAL" / "bin" / "sonette_control.dll"
ENV_DLL_PATH = "SONETTE_HAL_DLL"

# 与 HAL/interface.h 的 SonetteStatus 保持一致
SONETTE_OK = 0
SONETTE_ERR_INVALID_ARG = -1
SONETTE_ERR_NO_ADB = -2
SONETTE_ERR_NO_DEVICE = -3
SONETTE_ERR_SPAWN = -4
SONETTE_ERR_TIMEOUT = -5
SONETTE_ERR_IO = -6
SONETTE_ERR_STATE = -7
SONETTE_ERR_BUFFER = -8

STATUS_NAMES = {
    SONETTE_OK: "OK",
    SONETTE_ERR_INVALID_ARG: "INVALID_ARG",
    SONETTE_ERR_NO_ADB: "NO_ADB",
    SONETTE_ERR_NO_DEVICE: "NO_DEVICE",
    SONETTE_ERR_SPAWN: "SPAWN",
    SONETTE_ERR_TIMEOUT: "TIMEOUT",
    SONETTE_ERR_IO: "IO",
    SONETTE_ERR_STATE: "STATE",
    SONETTE_ERR_BUFFER: "BUFFER",
}

# 截图通道(与 HAL/interface.h 的 SonetteCaptureMethod 对应)
CAPTURE_AUTO = 0  # 首次截图时逐个实测, 选最快的
CAPTURE_PNG = 1  # adb exec-out screencap -p
CAPTURE_RAW = 2  # adb exec-out screencap
CAPTURE_NEMU = 3  # MuMu IPC 直读显存

CAPTURE_NAMES = {
    CAPTURE_AUTO: "AUTO",
    CAPTURE_PNG: "PNG",
    CAPTURE_RAW: "RAW",
    CAPTURE_NEMU: "NEMU",
}


class HalError(RuntimeError):
    """HAL 调用失败。code 为 interface.h 里的 SonetteStatus。"""

    def __init__(self, code: int, message: str = "", operation: str = "") -> None:
        self.code = code
        self.operation = operation
        name = STATUS_NAMES.get(code, f"UNKNOWN({code})")
        detail = f"{operation}: {message}" if operation else message
        super().__init__(f"[{name}] {detail}" if detail else f"[{name}]")


def _resolve_dll_path(dll_path: str | os.PathLike | None) -> Path:
    if dll_path is not None:
        return Path(dll_path)
    from_env = os.environ.get(ENV_DLL_PATH)
    if from_env:
        return Path(from_env)
    return DEFAULT_DLL_PATH


class _Library:
    """DLL 与其函数签名。模块内只加载一次。"""

    def __init__(self, dll_path: Path) -> None:
        if not dll_path.exists():
            raise FileNotFoundError(
                f"找不到 HAL 动态库: {dll_path}\n"
                f"请先构建: cmake -S HAL -B HAL/build && cmake --build HAL/build"
            )
        self.path = dll_path
        # DLL 静态链接了运行时, 只依赖 KERNEL32/msvcrt, 不需要 add_dll_directory
        self.dll = ctypes.WinDLL(str(dll_path))
        self._bind()

    def _bind(self) -> None:
        dll = self.dll
        handle = ctypes.c_void_p

        dll.strgHAL_Device_GetSonetteVersion.restype = ctypes.c_char_p

        dll.pgHAL_Create_Controller.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        dll.pgHAL_Create_Controller.restype = handle
        dll.vgHAL_Destroy_Controller.argtypes = [handle]

        for name in ("strgHAL_Device_GetLastError", "strgHAL_Device_GetSerial"):
            getattr(dll, name).argtypes = [handle]
            getattr(dll, name).restype = ctypes.c_char_p

        for name in (
            "s32gHAL_Device_GetLastStatus",
            "s32gHAL_Device_GetWidth",
            "s32gHAL_Device_GetHeight",
        ):
            getattr(dll, name).argtypes = [handle]
            getattr(dll, name).restype = ctypes.c_int

        # 按"除 handle 外的 int 参数个数"分组, 与 interface.h 的签名逐一对齐。
        # 签名写错的代价是 ctypes 在调用时抛 "takes N arguments", 所以这里必须精确。
        int_arity: dict[int, tuple[str, ...]] = {
            1: ("s32gHAL_Device_SetMinInterval", "s32gHAL_Device_SetSwipeMinDistance"),
            2: (
                "s32gHAL_Device_SetSize",
                "s32gHAL_Device_SetReference",
                "s32gHAL_Device_SetHumanize",
                "s32gHAL_Click_TapPoint",
                "s32gHAL_Click_TapPoint_Ref",
            ),
            3: ("s32gHAL_Click_LongPress", "s32gHAL_Click_LongPress_Ref"),
            4: ("s32gHAL_Click_TapBox", "s32gHAL_Click_TapBox_Ref"),
            5: ("s32gHAL_Swipe_Swipe", "s32gHAL_Swipe_Swipe_Ref", "s32gHAL_Swipe_SwipeVector"),
        }
        for arity, names in int_arity.items():
            for name in names:
                function = getattr(dll, name)
                function.argtypes = [handle] + [ctypes.c_int] * arity
                function.restype = ctypes.c_int

        dll.s32gHAL_Device_SetSwipeDurationScale.argtypes = [handle, ctypes.c_double]
        dll.s32gHAL_Device_SetSwipeDurationScale.restype = ctypes.c_int

        dll.s32gHAL_Device_Screencap.argtypes = [
            handle,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        dll.s32gHAL_Device_Screencap.restype = ctypes.c_int

        dll.s32gHAL_Device_SetScreencapMethod.argtypes = [handle, ctypes.c_int]
        dll.s32gHAL_Device_SetScreencapMethod.restype = ctypes.c_int
        for name in ("s32gHAL_Device_GetScreencapMethod", "s32gHAL_Device_GetScreencapCost"):
            getattr(dll, name).argtypes = [handle]
            getattr(dll, name).restype = ctypes.c_int

        for name in (
            "s32gHAL_Device_IsAppRunning",
            "s32gHAL_Device_IsAppForeground",
            "s32gHAL_Device_LaunchApp",
        ):
            getattr(dll, name).argtypes = [handle, ctypes.c_char_p]
            getattr(dll, name).restype = ctypes.c_int

        self._bind_vision()
        image = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        point = ctypes.POINTER(ctypes.c_int)
        score = ctypes.POINTER(ctypes.c_float)
        dll.s32gHAL_Match_MatchTemplate.argtypes = image * 2 + [point, point, score]
        dll.s32gHAL_Match_MatchTemplate.restype = ctypes.c_int
        dll.s32gHAL_Match_MatchColor.argtypes = image + [ctypes.c_uint, ctypes.c_int, score]
        dll.s32gHAL_Match_MatchColor.restype = ctypes.c_int

    def _bind_vision(self) -> None:
        """视觉模块(SonetteVision 句柄独立于设备句柄)。"""
        dll = self.dll
        vision = ctypes.c_void_p

        dll.pgHAL_Create_Vision.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        dll.pgHAL_Create_Vision.restype = vision
        dll.vgHAL_Destroy_Vision.argtypes = [vision]

        for name in ("strgHAL_Vision_GetLastError", "strgHAL_Vision_GetLabel"):
            getattr(dll, name).argtypes = [vision, ctypes.c_int] if name.endswith("GetLabel") else [vision]
            getattr(dll, name).restype = ctypes.c_char_p

        for name in (
            "s32gHAL_Vision_GetLastStatus",
            "s32gHAL_Vision_GetInputWidth",
            "s32gHAL_Vision_GetInputHeight",
            "s32gHAL_Vision_GetLabelCount",
        ):
            getattr(dll, name).argtypes = [vision]
            getattr(dll, name).restype = ctypes.c_int

        dll.s32gHAL_Vision_SetThreshold.argtypes = [vision, ctypes.c_float, ctypes.c_float]
        dll.s32gHAL_Vision_SetThreshold.restype = ctypes.c_int

        dll.s32gHAL_Vision_Detect.argtypes = [
            vision,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        dll.s32gHAL_Vision_Detect.restype = ctypes.c_int


_LIBRARY_CACHE: dict[Path, _Library] = {}


def _library(dll_path: Path) -> _Library:
    library = _LIBRARY_CACHE.get(dll_path)
    if library is None:
        library = _Library(dll_path)
        _LIBRARY_CACHE[dll_path] = library
    return library


def hal_version(dll_path: str | os.PathLike | None = None) -> str:
    """HAL 动态库版本号, 用于启动自检。"""
    lib = _library(_resolve_dll_path(dll_path))
    return lib.dll.strgHAL_Device_GetSonetteVersion().decode("utf-8")


class ImageMatcher:
    """无设备、无模型依赖的 BGR24 区域匹配。"""

    def __init__(self, dll_path=None):
        self.dll = _library(_resolve_dll_path(dll_path)).dll

    @staticmethod
    def _image(array):
        import numpy as np

        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3 or not array.size:
            raise ValueError("需要非空 uint8 BGR 图像")
        data = np.ascontiguousarray(array)
        return data.ctypes.data_as(ctypes.c_void_p), data.shape[1], data.shape[0]

    def template(self, image, template):
        x, y, score = ctypes.c_int(), ctypes.c_int(), ctypes.c_float()
        code = self.dll.s32gHAL_Match_MatchTemplate(
            *self._image(image), *self._image(template), ctypes.byref(x), ctypes.byref(y), ctypes.byref(score)
        )
        if code:
            raise HalError(code, "模板过大、亮度恒定或匹配失败", "MatchTemplate")
        return x.value, y.value, score.value

    def color(self, image, rgb, tolerance):
        if len(rgb) != 3 or any(not isinstance(v, int) or not 0 <= v <= 255 for v in (*rgb, tolerance)):
            raise ValueError("RGB 和容差必须为 0 到 255 的整数")
        r, g, b = rgb
        ratio = ctypes.c_float()
        code = self.dll.s32gHAL_Match_MatchColor(
            *self._image(image), (r << 16) | (g << 8) | b, tolerance, ctypes.byref(ratio)
        )
        if code:
            raise HalError(code, "区域颜色匹配失败", "MatchColor")
        return ratio.value


class Control:
    """一台设备的输入控制器(点击 / 长按 / 滑动)。

    用法::

        with Control() as control:          # 自动探测 adb 与设备
            control.tap_box(600, 300, 700, 400)

    构造失败(找不到 adb / 没有设备 / 解析分辨率失败)会抛 HalError,
    异常里带 HAL 给出的中文原因。
    """

    def __init__(
        self,
        serial: str = "",
        adb_path: str = "",
        dll_path: str | os.PathLike | None = None,
    ) -> None:
        self._lib = _library(_resolve_dll_path(dll_path))
        self._handle = self._lib.dll.pgHAL_Create_Controller(serial.encode("utf-8"), adb_path.encode("utf-8"))
        if not self._handle:
            raise HalError(SONETTE_ERR_STATE, "pgHAL_Create_Controller 返回空句柄(内存不足?)", "create")

        status = self._lib.dll.s32gHAL_Device_GetLastStatus(self._handle)
        if status != SONETTE_OK:
            message = self._last_error()
            self._destroy()
            raise HalError(status, message, "create")

    # ── 生命周期 ────────────────────────────────────────────────

    def _destroy(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            self._lib.dll.vgHAL_Destroy_Controller(handle)

    def close(self) -> None:
        self._destroy()

    def __enter__(self) -> "Control":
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
            raise HalError(SONETTE_ERR_STATE, "控制器已关闭", "call")
        return self._handle

    def _last_error(self) -> str:
        raw = self._lib.dll.strgHAL_Device_GetLastError(self._handle)
        return raw.decode("utf-8", "replace") if raw else ""

    def _check(self, code: int, operation: str) -> None:
        if code != SONETTE_OK:
            raise HalError(code, self._last_error(), operation)

    def _call(self, operation: str, *args) -> None:
        handle = self._require_handle()
        function = getattr(self._lib.dll, operation)
        self._check(function(handle, *args), operation)

    # ── 只读属性 ────────────────────────────────────────────────

    @property
    def serial(self) -> str:
        raw = self._lib.dll.strgHAL_Device_GetSerial(self._require_handle())
        return raw.decode("utf-8", "replace") if raw else ""

    @property
    def device_width(self) -> int:
        return self._lib.dll.s32gHAL_Device_GetWidth(self._require_handle())

    @property
    def device_height(self) -> int:
        return self._lib.dll.s32gHAL_Device_GetHeight(self._require_handle())

    @property
    def resolution(self) -> tuple[int, int]:
        return self.device_width, self.device_height

    # ── 配置 ────────────────────────────────────────────────────

    def set_humanize(self, enable: bool = True, jitter_px: int = 2) -> None:
        """拟人化: 动作点叠加 ±jitter_px 抖动。"""
        self._call("s32gHAL_Device_SetHumanize", 1 if enable else 0, jitter_px)

    def set_reference(self, width: int = 1920, height: int = 1080) -> None:
        """参考坐标系, 影响所有 _ref 接口。"""
        self._call("s32gHAL_Device_SetReference", width, height)

    def set_min_interval(self, milliseconds: int) -> None:
        """两次动作之间的最小间隔。"""
        self._call("s32gHAL_Device_SetMinInterval", milliseconds)

    def set_swipe_min_distance(self, pixels: int) -> None:
        """滑动端点距离下限, 小于该值不下发。"""
        self._call("s32gHAL_Device_SetSwipeMinDistance", pixels)

    def set_swipe_duration_scale(self, scale: float) -> None:
        """滑动时长倍率(默认 2.5, 因为 adb 的 input swipe 需要放慢)。"""
        self._require_handle()
        self._check(
            self._lib.dll.s32gHAL_Device_SetSwipeDurationScale(self._handle, float(scale)),
            "s32gHAL_Device_SetSwipeDurationScale",
        )

    # ── 点击 ────────────────────────────────────────────────────

    def tap(self, x: int, y: int) -> None:
        """点击设备像素坐标。"""
        self._call("s32gHAL_Click_TapPoint", int(x), int(y))

    def tap_box(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """点击框内(中心 60% 随机点) —— 与 Sonette 的 Engine.click(box) 语义一致。"""
        self._call("s32gHAL_Click_TapBox", int(x1), int(y1), int(x2), int(y2))

    def tap_ref(self, x: int, y: int) -> None:
        """点击参考坐标(1920x1080)。"""
        self._call("s32gHAL_Click_TapPoint_Ref", int(x), int(y))

    def tap_box_ref(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """点击参考坐标下的框。"""
        self._call("s32gHAL_Click_TapBox_Ref", int(x1), int(y1), int(x2), int(y2))

    # ── 长按 ────────────────────────────────────────────────────

    def long_press(self, x: int, y: int, duration_ms: int = 800) -> None:
        self._call("s32gHAL_Click_LongPress", int(x), int(y), int(duration_ms))

    def long_press_ref(self, x: int, y: int, duration_ms: int = 800) -> None:
        self._call("s32gHAL_Click_LongPress_Ref", int(x), int(y), int(duration_ms))

    # ── 滑动 ────────────────────────────────────────────────────

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        """从 (x1,y1) 滑到 (x2,y2), 设备像素。"""
        self._call("s32gHAL_Swipe_Swipe", int(x1), int(y1), int(x2), int(y2), int(duration_ms))

    def swipe_ref(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        """参考坐标下的滑动。"""
        self._call("s32gHAL_Swipe_Swipe_Ref", int(x1), int(y1), int(x2), int(y2), int(duration_ms))

    def swipe_vector(self, x: int, y: int, dx: int, dy: int, duration_ms: int = 300) -> None:
        """从 (x,y) 按向量 (dx,dy) 滑动, 常用于翻页/拖拽。"""
        self._call("s32gHAL_Swipe_SwipeVector", int(x), int(y), int(dx), int(dy), int(duration_ms))

    # ── 应用启停 ────────────────────────────────────────────────

    def is_app_running(self, package: str) -> bool:
        """目标包名的进程是否在跑。"""
        handle = self._require_handle()
        code = self._lib.dll.s32gHAL_Device_IsAppRunning(handle, package.encode("utf-8"))
        if code < 0:
            raise HalError(code, self._last_error(), "s32gHAL_Device_IsAppRunning")
        return code == 1

    def is_app_foreground(self, package: str) -> bool:
        """目标包名是否在前台。"""
        handle = self._require_handle()
        code = self._lib.dll.s32gHAL_Device_IsAppForeground(handle, package.encode("utf-8"))
        if code < 0:
            raise HalError(code, self._last_error(), "s32gHAL_Device_IsAppForeground")
        return code == 1

    def launch_app(self, package: str) -> None:
        """拉起应用(已在运行时相当于切到前台)。"""
        self._call("s32gHAL_Device_LaunchApp", package.encode("utf-8"))

    # ── 截图 ────────────────────────────────────────────────────

    def set_screencap_method(self, method: int) -> None:
        """选择截图通道；CAPTURE_AUTO 表示下次截图时实测选最快。"""
        self._call("s32gHAL_Device_SetScreencapMethod", int(method))

    @property
    def screencap_method(self) -> int:
        """当前实际使用的截图通道。"""
        return self._lib.dll.s32gHAL_Device_GetScreencapMethod(self._require_handle())

    @property
    def screencap_cost_ms(self) -> int:
        """上次截图耗时(毫秒)。"""
        return self._lib.dll.s32gHAL_Device_GetScreencapCost(self._require_handle())

    def screencap(self) -> tuple[bytes, int, int]:
        """截一帧, 返回 (BGR 原始字节, 宽, 高)。

        字节按行紧密排列(stride = width * 3), 可直接 np.frombuffer(...).reshape(h, w, 3)。
        内部按 device_width/device_height 预分配; 若实际分辨率与之不同(HAL 返回
        SONETTE_ERR_BUFFER), 会按真实尺寸重试一次。
        """
        handle = self._require_handle()
        function = self._lib.dll.s32gHAL_Device_Screencap

        width = ctypes.c_int(self.device_width)
        height = ctypes.c_int(self.device_height)
        capacity = max(width.value * height.value * 3, 16)
        buffer = ctypes.create_string_buffer(capacity)

        code = function(
            handle, ctypes.cast(buffer, ctypes.c_void_p), capacity, ctypes.byref(width), ctypes.byref(height)
        )
        if code == SONETTE_ERR_BUFFER:
            capacity = width.value * height.value * 3
            buffer = ctypes.create_string_buffer(capacity)
            code = function(
                handle,
                ctypes.cast(buffer, ctypes.c_void_p),
                capacity,
                ctypes.byref(width),
                ctypes.byref(height),
            )
        self._check(code, "s32gHAL_Device_Screencap")
        used = width.value * height.value * 3
        return buffer.raw[:used], width.value, height.value
