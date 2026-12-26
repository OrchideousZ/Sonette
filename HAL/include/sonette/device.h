/*********************************************************************************
 * File:    device.h
 * Brief:   设备、截图、应用与输入接口
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
#ifndef SONETTE_DEVICE_H
#define SONETTE_DEVICE_H

/*************************************include************************************/
/* Standard */
#ifdef __cplusplus
#include <cstdint>
#else
#include <stdint.h>
#endif
/* User */
#include "types.h"

/* 不透明句柄: 一台设备的输入控制器 */
typedef struct SonetteInput* SonetteHandle;

/* 截图通道: 对齐 MAA 的"多通道 + 实测选最快" */
enum SonetteCaptureMethod
{
    SONETTE_CAPTURE_AUTO = 0, /* 首次截图时逐个实测, 选最快的 */
    SONETTE_CAPTURE_PNG = 1,  /* adb exec-out screencap -p   (MAA: Encode) */
    SONETTE_CAPTURE_RAW = 2,  /* adb exec-out screencap       (原始帧头 + 像素) */
    SONETTE_CAPTURE_NEMU = 3, /* MuMu IPC 直读显存            (MAA: MumuExtras) */
};

#ifdef __cplusplus
extern "C"
{
#endif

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
* input:       serial-设备序列号，空时选择首台在线设备，adb_path-ADB 路径，空时自动探测
* output:      控制器句柄，内存不足返回 NULL，其他初始化失败可查询状态码
***********************************************************/
SONETTE_API SonetteHandle pgHAL_Create_Controller(const char* serial, const char* adb_path);

/***********************************************************
* Function:    vgHAL_Destroy_Controller(SonetteHandle handle)
* comment:     释放控制器、常驻 shell 和 MuMu IPC 连接
* input:       handle-控制器句柄
* output:      无
***********************************************************/
SONETTE_API void vgHAL_Destroy_Controller(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_GetLastStatus(SonetteHandle handle)
* comment:     最近一次操作的状态码
* input:       handle-控制器句柄
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_GetLastStatus(SonetteHandle handle);

/***********************************************************
* Function:    strgHAL_Device_GetLastError(SonetteHandle handle)
* comment:     最近一次错误的描述(下次操作前有效)
* input:       handle-控制器句柄
* output:      UTF-8 字符串
***********************************************************/
SONETTE_API const char* strgHAL_Device_GetLastError(SonetteHandle handle);

/***********************************************************
* Function:    strgHAL_Device_GetSerial(SonetteHandle handle)
* comment:     实际生效的序列号(自动选择后会被填上)
* input:       handle-控制器句柄
* output:      UTF-8 字符串
***********************************************************/
SONETTE_API const char* strgHAL_Device_GetSerial(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_GetWidth(SonetteHandle handle)
* comment:     设备宽度，截图后以实际帧尺寸为准
* input:       handle-控制器句柄
* output:      像素宽度
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_GetWidth(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_GetHeight(SonetteHandle handle)
* comment:     设备高度，截图后以实际帧尺寸为准
* input:       handle-控制器句柄
* output:      像素高度
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_GetHeight(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_Screencap(SonetteHandle handle, uint8_t* out_bgr, int32_t capacity, int32_t* out_width, int32_t* out_height)
* comment:     截取一帧并解码成 24bpp BGR(行紧密排列, stride = width * 3)
* input:       handle-控制器句柄，out_bgr-BGR 输出缓冲区，可为空，capacity-缓冲区字节数，out_width-帧宽输出指针，可为空，out_height-帧高输出指针，可为空
* output:      SONETTE_OK 表示成功，容量不足返回 SONETTE_ERR_BUFFER，其他负值表示失败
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
* input:       handle-控制器句柄，method-截图通道
* output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetScreencapMethod(SonetteHandle handle, int32_t method);

/***********************************************************
* Function:    s32gHAL_Device_GetScreencapMethod(SonetteHandle handle)
* comment:     当前实际使用的截图通道
* input:       handle-控制器句柄
* output:      实际通道编号，初始值为 PNG，空句柄返回 SONETTE_ERR_INVALID_ARG
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_GetScreencapMethod(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_GetScreencapCost(SonetteHandle handle)
* comment:     上次截图耗时(毫秒), 供上层做截图节流
* input:       handle-控制器句柄
* output:      毫秒
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_GetScreencapCost(SonetteHandle handle);

/***********************************************************
* Function:    s32gHAL_Device_SetSize(SonetteHandle handle, int32_t width, int32_t height)
* comment:     覆盖设备分辨率(默认自动探测)
* input:       handle-控制器句柄，width-宽度，height-高度
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetSize(SonetteHandle handle, int32_t width, int32_t height);

/***********************************************************
* Function:    s32gHAL_Device_SetReference(SonetteHandle handle, int32_t width, int32_t height)
* comment:     设置参考坐标系, 默认 1920x1080
* input:       handle-控制器句柄，width-宽度，height-高度
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetReference(SonetteHandle handle, int32_t width, int32_t height);

/***********************************************************
* Function:    s32gHAL_Device_SetHumanize(SonetteHandle handle, int32_t enable, int32_t jitter_px)
* comment:     拟人化开关与抖动半径(默认开启, ±2px)
* input:       handle-控制器句柄，enable-非零时启用拟人化，jitter_px-抖动半径
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetHumanize(SonetteHandle handle, int32_t enable, int32_t jitter_px);

/***********************************************************
* Function:    s32gHAL_Device_SetMinInterval(SonetteHandle handle, int32_t milliseconds)
* comment:     两次动作之间的最小间隔
* input:       handle-控制器句柄，milliseconds-间隔毫秒数，零表示不限
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetMinInterval(SonetteHandle handle, int32_t milliseconds);

/***********************************************************
* Function:    s32gHAL_Device_SetSwipeMinDistance(SonetteHandle handle, int32_t pixels)
* comment:     滑动端点距离下限, 小于该值不下发(默认 10)
* input:       handle-控制器句柄，pixels-最短距离像素数
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetSwipeMinDistance(SonetteHandle handle, int32_t pixels);

/***********************************************************
* Function:    s32gHAL_Device_SetSwipeDurationScale(SonetteHandle handle, double scale)
* comment:     滑动时长倍率(默认 2.5, adb 的 input swipe 需要放慢才生效)
* input:       handle-控制器句柄，scale-时长倍率，范围 (0, 100]
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_SetSwipeDurationScale(SonetteHandle handle, double scale);

/***********************************************************
* Function:    s32gHAL_Click_TapPoint(SonetteHandle handle, int32_t x, int32_t y)
* comment:     点击设备像素坐标(叠加 ±jitter 抖动)
* input:       handle-控制器句柄，x-横坐标，y-纵坐标
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_TapPoint(SonetteHandle handle, int32_t x, int32_t y);

/***********************************************************
* Function:    s32gHAL_Click_TapBox(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
* comment:     点击框内(中心 60% 随机点 + 抖动), 语义同 Sonette 的 click(box)
* input:       handle-控制器句柄，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_TapBox(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2);

/***********************************************************
* Function:    s32gHAL_Click_TapPoint_Ref(SonetteHandle handle, int32_t x, int32_t y)
* comment:     点击参考坐标(1920x1080)
* input:       handle-控制器句柄，x-横坐标，y-纵坐标
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_TapPoint_Ref(SonetteHandle handle, int32_t x, int32_t y);

/***********************************************************
* Function:    s32gHAL_Click_TapBox_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
* comment:     点击参考坐标下的框
* input:       handle-控制器句柄，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_TapBox_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2);

/***********************************************************
* Function:    s32gHAL_Click_LongPress(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms)
* comment:     长按设备像素坐标(用起终点相同的 swipe 实现)
* input:       handle-控制器句柄，x-横坐标，y-纵坐标，duration_ms-时长毫秒数
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_LongPress(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms);

/***********************************************************
* Function:    s32gHAL_Click_LongPress_Ref(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms)
* comment:     长按参考坐标
* input:       handle-控制器句柄，x-横坐标，y-纵坐标，duration_ms-时长毫秒数
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Click_LongPress_Ref(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms);

/***********************************************************
* Function:    s32gHAL_Swipe_Swipe(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
* comment:     滑动(时长乘 swipe_duration_scale, 端点距离过短则不下发)
* input:       handle-控制器句柄，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标，duration_ms-时长毫秒数
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Swipe_Swipe(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms);

/***********************************************************
* Function:    s32gHAL_Swipe_Swipe_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
* comment:     参考坐标下的滑动
* input:       handle-控制器句柄，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标，duration_ms-时长毫秒数
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Swipe_Swipe_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms);

/***********************************************************
* Function:    s32gHAL_Swipe_SwipeVector(SonetteHandle handle, int32_t x, int32_t y, int32_t dx, int32_t dy, int32_t duration_ms)
* comment:     相对滑动: 从 (x, y) 起按向量 (dx, dy) 滑动, 常用于翻页/拖拽
* input:       handle-控制器句柄，x-横坐标，y-纵坐标，dx-横向位移，dy-纵向位移，duration_ms-时长毫秒数
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Swipe_SwipeVector(
    SonetteHandle handle, int32_t x, int32_t y, int32_t dx, int32_t dy, int32_t duration_ms);

/***********************************************************
* Function:    s32gHAL_Device_IsAppRunning(SonetteHandle handle, const char* package)
* comment:     判断指定包名的进程是否在跑(走 pidof, 不需要设备端 grep)
* input:       handle-控制器句柄，package-应用包名
* output:      1 在运行 / 0 没运行 / 负数为错误码
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_IsAppRunning(SonetteHandle handle, const char* package);

/***********************************************************
* Function:    s32gHAL_Device_IsAppForeground(SonetteHandle handle, const char* package)
* comment:     判断目标包名是否在前台(解析 dumpsys window 的 mCurrentFocus)
* input:       handle-控制器句柄，package-应用包名
* output:      1 在前台 / 0 不在前台 / 负数为错误码
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_IsAppForeground(SonetteHandle handle, const char* package);

/***********************************************************
* Function:    s32gHAL_Device_LaunchApp(SonetteHandle handle, const char* package)
* comment:     拉起应用(monkey LAUNCHER); 已在运行时相当于切到前台
* input:       handle-控制器句柄，package-应用包名
* output:      SONETTE_OK 表示命令成功，负值表示失败
***********************************************************/
SONETTE_API int32_t s32gHAL_Device_LaunchApp(SonetteHandle handle, const char* package);

#ifdef __cplusplus
}   /* extern "C" */
#endif

#endif /* SONETTE_DEVICE_H */
