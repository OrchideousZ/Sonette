/*********************************************************************************
 * File:    interface.h
 * Brief:   HAL 层唯一对外接口 —— 稳定 C ABI
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
#ifndef __SONETTE_HAL_INTERFACE_H__
#define __SONETTE_HAL_INTERFACE_H__

#include <cstdint>

#if defined(_WIN32)
#  if defined(SONETTE_HAL_BUILD)
#    define SONETTE_API __declspec(dllexport)
#  else
#    define SONETTE_API __declspec(dllimport)
#  endif
#else
#  define SONETTE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* 不透明句柄: 一台设备的输入控制器 */
typedef struct SonetteInput* SonetteHandle;

/* 返回码: 0 成功, 负数失败 */
enum SonetteStatus
{
    SONETTE_OK = 0, /* 已发送的 input 命令等待设备端退出码 0，界面变化由上层验证 */
    SONETTE_ERR_INVALID_ARG = -1, /* 参数非法(空 handle / 非法数值) */
    SONETTE_ERR_NO_ADB = -2,      /* 找不到 adb 可执行文件 */
    SONETTE_ERR_NO_DEVICE = -3,   /* adb 可用但没有可用的设备 */
    SONETTE_ERR_SPAWN = -4,       /* 进程创建失败 */
    SONETTE_ERR_TIMEOUT = -5,     /* adb 命令超时 */
    SONETTE_ERR_IO = -6,          /* 写入/查询失败(设备掉线等) */
    SONETTE_ERR_STATE = -7,       /* 未初始化或已失效 */
    SONETTE_ERR_BUFFER = -8       /* 调用方缓冲区不足(所需尺寸已写入出参) */
};

/* 截图通道: 对齐 MAA 的"多通道 + 实测选最快" */
enum SonetteCaptureMethod
{
    SONETTE_CAPTURE_AUTO = 0, /* 首次截图时逐个实测, 选最快的 */
    SONETTE_CAPTURE_PNG = 1,  /* adb exec-out screencap -p   (MAA: Encode) */
    SONETTE_CAPTURE_RAW = 2,  /* adb exec-out screencap       (原始帧头 + 像素) */
    SONETTE_CAPTURE_NEMU = 3, /* MuMu IPC 直读显存            (MAA: MumuExtras) */
};

/***********************************************************
* Function:    strgHAL_Device_GetSonetteVersion(void)
* comment:     版本号, 用于构建链验收与启动自检
* input:       无
* output:      "主.次" 形式的版本字符串, 如 "0.00"
***********************************************************/
SONETTE_API const char* strgHAL_Device_GetSonetteVersion(void);

/***********************************************************
* Function:    pgHAL_Create_Controller(const char* serial, const char* adb_path)
* comment:     创建控制器并连接设备(定位 adb → 选设备 → 查分辨率 → 起常驻 shell)
* input:       serial = adb 序列号(NULL/"" 为自动选第一台)
*              adb_path = adb 路径(NULL/"" 走 %ADB_PATH% → PATH → 常见目录)
* output:      handle; 仅在内存不足时返回 NULL, 其它失败需查 last_status
***********************************************************/
SONETTE_API SonetteHandle pgHAL_Create_Controller(const char* serial, const char* adb_path);

/***********************************************************
* Function:    vgHAL_Destroy_Controller(SonetteHandle handle)
* comment:     释放控制器、常驻 shell 和 MuMu IPC 连接
* input:       handle
* output:      无
***********************************************************/
SONETTE_API void vgHAL_Destroy_Controller(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_GetLastStatus(SonetteHandle handle)
* comment:     最近一次操作的状态码
* input:       handle
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_GetLastStatus(SonetteHandle handle);

/***********************************************************
* Function:    strgHAL_Device_GetLastError(SonetteHandle handle)
* comment:     最近一次错误的描述(下次操作前有效)
* input:       handle
* output:      UTF-8 字符串
***********************************************************/
SONETTE_API const char* strgHAL_Device_GetLastError(SonetteHandle handle);

/***********************************************************
* Function:    strgHAL_Device_GetSerial(SonetteHandle handle)
* comment:     实际生效的序列号(自动选择后会被填上)
* input:       handle
* output:      UTF-8 字符串
***********************************************************/
SONETTE_API const char* strgHAL_Device_GetSerial(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_GetWidth(SonetteHandle handle)
* comment:     设备宽度(来自 adb shell wm size)
* input:       handle
* output:      像素宽度
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_GetWidth(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_GetHeight(SonetteHandle handle)
* comment:     设备高度(来自 adb shell wm size)
* input:       handle
* output:      像素高度
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_GetHeight(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_Screencap(SonetteHandle handle, uint8_t* out_bgr,
*                                      int32_t capacity, int32_t* out_width, int32_t* out_height)
* comment:     截取一帧并解码成 24bpp BGR(行紧密排列, stride = width * 3)
* input:       handle, out_bgr输出缓冲(传 NULL 只取尺寸), capacity字节容量,
*              out_width/out_height尺寸出参(可为 NULL)
* output:      SONETTE_OK / SONETTE_ERR_BUFFER(容量不足, 尺寸已写入) / 其它错误
* note:        走 adb exec-out screencap -p。用 exec-out 而不是 shell, 是为了避开 PTY 的
*              换行转换(Windows 上会把 LF 改成 CRLF, 直接破坏 PNG 二进制)
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_Screencap(
    SonetteHandle handle,
    uint8_t* out_bgr,
    int32_t capacity,
    int32_t* out_width,
    int32_t* out_height);

/***********************************************************
* Function:    s32gHAL_Device_SetScreencapMethod(SonetteHandle handle, int32_t method)
* comment:     指定截图通道; SONETTE_CAPTURE_AUTO 表示下次截图时实测选最快
* input:       handle, method见 SonetteCaptureMethod
* output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetScreencapMethod(SonetteHandle handle, int32_t method);

/***********************************************************
* Function:    s32gHAL_Device_GetScreencapMethod(SonetteHandle handle)
* comment:     当前实际使用的截图通道
* input:       handle
* output:      SonetteCaptureMethod; 未截图过时返回 0
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_GetScreencapMethod(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_GetScreencapCost(SonetteHandle handle)
* comment:     上次截图耗时(毫秒), 供上层做截图节流
* input:       handle
* output:      毫秒
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_GetScreencapCost(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_SetSize(SonetteHandle handle, int32_t width, int32_t height)
* comment:     覆盖设备分辨率(默认自动探测)
* input:       handle, 宽, 高
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetSize(SonetteHandle handle, int32_t width, int32_t height);

/***********************************************************
* Function:    s32gHAL_Device_SetReference(SonetteHandle handle, int32_t width, int32_t height)
* comment:     设置参考坐标系, 默认 1920x1080
* input:       handle, 宽, 高
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetReference(SonetteHandle handle, int32_t width, int32_t height);

/***********************************************************
* Function:    s32gHAL_Device_SetHumanize(SonetteHandle handle, int32_t enable, int32_t jitter_px)
* comment:     拟人化开关与抖动半径(默认开启, ±2px)
* input:       handle, enable(0 关闭), jitter_px
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetHumanize(SonetteHandle handle, int32_t enable, int32_t jitter_px);

/***********************************************************
* Function:    s32gHAL_Device_SetMinInterval(SonetteHandle handle, int32_t milliseconds)
* comment:     两次动作之间的最小间隔
* input:       handle, 毫秒(0 = 不限制)
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetMinInterval(SonetteHandle handle, int32_t milliseconds);

/***********************************************************
* Function:    s32gHAL_Device_SetSwipeMinDistance(SonetteHandle handle, int32_t pixels)
* comment:     滑动端点距离下限, 小于该值不下发(默认 10)
* input:       handle, 像素
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetSwipeMinDistance(SonetteHandle handle, int32_t pixels);

/***********************************************************
* Function:    s32gHAL_Device_SetSwipeDurationScale(SonetteHandle handle, double scale)
* comment:     滑动时长倍率(默认 2.5, adb 的 input swipe 需要放慢才生效)
* input:       handle, 倍率(0, 100]
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetSwipeDurationScale(SonetteHandle handle, double scale);

/***********************************************************
* Function:    s32gHAL_Click_TapPoint(SonetteHandle handle, int32_t x, int32_t y)
* comment:     点击设备像素坐标(叠加 ±jitter 抖动)
* input:       handle, 坐标
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_TapPoint(SonetteHandle handle, int32_t x, int32_t y);

/***********************************************************
* Function:    s32gHAL_Click_TapBox(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
* comment:     点击框内(中心 60% 随机点 + 抖动), 语义同 Sonette 的 click(box)
* input:       handle, 框的四边
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_TapBox(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2);

/***********************************************************
* Function:    s32gHAL_Click_TapPoint_Ref(SonetteHandle handle, int32_t x, int32_t y)
* comment:     点击参考坐标(1920x1080)
* input:       handle, 参考坐标
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_TapPoint_Ref(SonetteHandle handle, int32_t x, int32_t y);

/***********************************************************
* Function:    s32gHAL_Click_TapBox_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
* comment:     点击参考坐标下的框
* input:       handle, 参考坐标下的框的四边
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_TapBox_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2);

/***********************************************************
* Function:    s32gHAL_Click_LongPress(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms)
* comment:     长按设备像素坐标(用起终点相同的 swipe 实现)
* input:       handle, 坐标, 时长(毫秒)
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_LongPress(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms);

/***********************************************************
* Function:    s32gHAL_Click_LongPress_Ref(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms)
* comment:     长按参考坐标
* input:       handle, 参考坐标, 时长(毫秒)
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_LongPress_Ref(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms);

/***********************************************************
* Function:    s32gHAL_Swipe_Swipe(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
* comment:     滑动(时长乘 swipe_duration_scale, 端点距离过短则不下发)
* input:       handle, 起止坐标, 时长(毫秒)
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Swipe_Swipe(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms);

/***********************************************************
* Function:    s32gHAL_Swipe_Swipe_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
* comment:     参考坐标下的滑动
* input:       handle, 参考坐标起止点, 时长(毫秒)
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Swipe_Swipe_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms);

/***********************************************************
* Function:    s32gHAL_Swipe_SwipeVector(SonetteHandle handle, int32_t x, int32_t y, int32_t dx, int32_t dy, int32_t duration_ms)
* comment:     相对滑动: 从 (x, y) 起按向量 (dx, dy) 滑动, 常用于翻页/拖拽
* input:       handle, 起点, 向量, 时长(毫秒)
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Swipe_SwipeVector(
    SonetteHandle handle, int32_t x, int32_t y, int32_t dx, int32_t dy, int32_t duration_ms);

/***********************************************************
* Function:    s32gHAL_Device_IsAppRunning(SonetteHandle handle, const char* package)
* comment:     判断指定包名的进程是否在跑(走 pidof, 不需要设备端 grep)
* input:       handle, package包名
* output:      1 在运行 / 0 没运行 / 负数为错误码
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_IsAppRunning(SonetteHandle handle, const char* package);

/***********************************************************
* Function:    s32gHAL_Device_IsAppForeground(SonetteHandle handle, const char* package)
* comment:     判断目标包名是否在前台(解析 dumpsys window 的 mCurrentFocus)
* input:       handle, package包名
* output:      1 在前台 / 0 不在前台 / 负数为错误码
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_IsAppForeground(SonetteHandle handle, const char* package);

/***********************************************************
* Function:    s32gHAL_Device_LaunchApp(SonetteHandle handle, const char* package)
* comment:     拉起应用(monkey LAUNCHER); 已在运行时相当于切到前台
* input:       handle, package包名
* output:      SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_INVALID_ARG
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_LaunchApp(SonetteHandle handle, const char* package);

/* ═════════════════════════════════════════════════════════════
 * 视觉模块(YOLO / TFLite)
 * 与设备句柄独立: 一台设备可以配一个视觉句柄, 也可以不配。
 * 依赖运行时的 tensorflowlite_c.dll(放到可执行文件目录或 PATH)。
 * ═════════════════════════════════════════════════════════════ */

/* 不透明句柄: 一个已加载的 YOLO 模型实例 */
typedef struct SonetteVision* SonetteVisionHandle;

/***********************************************************
* Function:    pgHAL_Create_Vision(const char* model_path, const char* labels_path)
* comment:     加载 TFLite 模型与标签文件, 建立视觉句柄
* input:       model_path = .tflite 路径; labels_path = 标签文件(每行一个类别名, # 开头为注释)
* output:      handle; 仅内存不足返回 NULL, 其它失败需查 GetLastStatus
***********************************************************/
SONETTE_API SonetteVisionHandle pgHAL_Create_Vision(const char* model_path, const char* labels_path);

/***********************************************************
* Function:    vgHAL_Destroy_Vision(SonetteVisionHandle handle)
* comment:     释放解释器、模型与动态库句柄
* input:       handle
* output:      无
***********************************************************/
SONETTE_API void vgHAL_Destroy_Vision(SonetteVisionHandle handle);

/***********************************************************
* Function:    s32gHAL_Vision_GetLastStatus(SonetteVisionHandle handle)
* comment:     最近一次操作的状态码
* input:       handle
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_GetLastStatus(SonetteVisionHandle handle);

/***********************************************************
* Function:    strgHAL_Vision_GetLastError(SonetteVisionHandle handle)
* comment:     最近一次错误的描述(下次操作前有效)
* input:       handle
* output:      UTF-8 字符串
***********************************************************/
SONETTE_API const char* strgHAL_Vision_GetLastError(SonetteVisionHandle handle);

/***********************************************************
* Function:    s32gHAL_Vision_GetInputWidth(SonetteVisionHandle handle)
* comment:     模型输入宽度(从输入张量读取)
* input:       handle
* output:      像素宽度
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_GetInputWidth(SonetteVisionHandle handle);

/***********************************************************
* Function:    s32gHAL_Vision_GetInputHeight(SonetteVisionHandle handle)
* comment:     模型输入高度(从输入张量读取)
* input:       handle
* output:      像素高度
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_GetInputHeight(SonetteVisionHandle handle);

/***********************************************************
* Function:    s32gHAL_Vision_GetLabelCount(SonetteVisionHandle handle)
* comment:     标签文件里的类别数
* input:       handle
* output:      类别数
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_GetLabelCount(SonetteVisionHandle handle);

/***********************************************************
* Function:    s32gHAL_Vision_GetOutputDims(SonetteVisionHandle handle, int32_t* dims, int32_t capacity)
* comment:     取输出张量形状(核对模型布局; 3 维时要求 [1, 4+C, N])
* input:       handle, dims维度出参, capacity最多写几个
* output:      维度个数; 负数为错误码
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_GetOutputDims(SonetteVisionHandle handle, int32_t* dims, int32_t capacity);

/***********************************************************
* Function:    strgHAL_Vision_GetLabel(SonetteVisionHandle handle, int32_t cls_id)
* comment:     取类别名
* input:       handle, cls_id类别下标
* output:      类别名; 越界返回空串
***********************************************************/
SONETTE_API const char* strgHAL_Vision_GetLabel(SonetteVisionHandle handle, int32_t cls_id);

/***********************************************************
* Function:    s32gHAL_Vision_SetThreshold(SonetteVisionHandle handle, float conf, float iou)
* comment:     设置置信度阈值与 NMS 的 IoU 阈值(默认 0.4 / 0.45)
* input:       handle, conf(0~1), iou(0~1)
* output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_SetThreshold(SonetteVisionHandle handle, float conf, float iou);

/***********************************************************
* Function:    s32gHAL_Vision_Detect(SonetteVisionHandle handle, const uint8_t* bgr,
*                                   int32_t width, int32_t height, float* out_boxes,
*                                   int32_t max_boxes, int32_t* out_count)
* comment:     对一帧 BGR 图像做检测(任意分辨率, 内部缩放到模型输入尺寸)
* input:       handle, bgr图像数据, 宽高, out_boxes缓冲, max_boxes容量, out_count框数出参
* output:      SONETTE_OK 或错误码; 结果每框 6 个 float: x1,y1,x2,y2,conf,cls_id
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_Detect(
    SonetteVisionHandle handle,
    const uint8_t* bgr,
    int32_t width,
    int32_t height,
    float* out_boxes,
    int32_t max_boxes,
    int32_t* out_count);

/***********************************************************
* Function:    s32gHAL_Match_MatchTemplate(
                    const uint8_t* image, int32_t w, int32_t h, const uint8_t* templ, int32_t tw, int32_t th,
                    int32_t* x, int32_t* y, float* score)
* comment:     模板匹配
* input:       image-原图，w-原图宽，h-原图高，templ-模板，tw-模板宽，th-模板高，x-匹配横坐标，y-匹配纵坐标，score-匹配分数
* output:      SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_INVALID_ARG
***********************************************************/
SONETTE_API int32_t s32gHAL_Match_MatchTemplate(
    const uint8_t* image, int32_t w, int32_t h, const uint8_t* templ, int32_t tw, int32_t th,
    int32_t* x, int32_t* y, float* score);

/***********************************************************
* Function:    s32gHAL_Match_MatchColor(const uint8_t* image, int32_t w, int32_t h, uint32_t rgb, int32_t tolerance, float* ratio)
* comment:     颜色匹配检查
* input:       image-搜索区域，w-搜索区域宽，h-搜索区域高，rgb-目标颜色，tolerance-颜色容差，ratio-匹配像素占比
* output:      SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_INVALID_ARG
***********************************************************/
SONETTE_API int32_t s32gHAL_Match_MatchColor(
    const uint8_t* image, int32_t w, int32_t h, uint32_t rgb, int32_t tolerance, float* ratio);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* __SONETTE_HAL_INTERFACE_H__ */
