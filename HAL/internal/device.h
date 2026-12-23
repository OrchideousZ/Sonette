/*********************************************************************************
 * File:    device.h
 * Brief:   HAL内部头文件
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
#ifndef __SONETTE_HAL_INTERNAL_DEVICE_H__
#define __SONETTE_HAL_INTERNAL_DEVICE_H__

/*************************************include************************************/
#include <chrono>
#include <mutex>
#include <random>
#include <string>
#include <vector>
#include <cstdint>
#include "../interface.h"

/*
 * 版本号: "主.次", 例如 LOW 写 "00"/"01" 时版本串为 "0.00"/"0.01"
 * 必须是字符串宏: 数字宏的 00/01 是八进制字面量, 前导零会被吃掉, 拼不出 "00"
 * 拼接用相邻字面量(编译期完成), 不要用 '+' —— 那是指针算术
 */
#define SONETTE_VERSION_HIGH        "0"
#define SONETTE_VERSION_LOW         "00"
#define SONETTE_VERSION_STRING      SONETTE_VERSION_HIGH "." SONETTE_VERSION_LOW
/* ─────────────────────────────────────────────────────────────
 * 控制器状态(不透明句柄的真实类型)
 * ───────────────────────────────────────────────────────────── */
struct SonetteInput
{
    std::string serial;         /* 实际生效的 adb 序列号 */
    std::wstring adb_exe;       /* adb 可执行文件(宽字符, 兼容中文路径) */

    int32_t device_width = 1280;    /* 设备分辨率, 来自 wm size */
    int32_t device_height = 720;
    int32_t reference_width = 1920; /* 参考坐标系 */
    int32_t reference_height = 1080;

    bool humanize = true;       /* 拟人化开关 */
    int32_t jitter = 2;             /* 抖动半径(px) */
    int32_t min_interval_ms = 0;    /* 两次动作最小间隔 */

    int32_t swipe_min_distance = 10;      /* 短于此距离的滑动不下发 */
    double swipe_duration_scale = 2.5; /* adb 滑动时长倍率 */

    bool ready = false;  /* 初始化是否成功 */
    int32_t status = SONETTE_OK;
    std::string error;
    std::vector<uint8_t> frame_buffer;  /* 最近一帧的 BGR24 像素(stride = width * 3) */
    int32_t frame_width = 0;
    int32_t frame_height = 0;

    /* ── 截图通道(MAA: Encode / Raw / emulator extras) ── */
    int32_t capture_method = 0;   /* SonetteCaptureMethod: 0=Auto 1=Png 2=Raw 3=Nemu */
    int32_t active_method = 1;    /* 实际在用的通道 */
    bool capture_resolved = false; /* Auto 是否已测速选路 */
    int32_t capture_cost_ms = 0;  /* 上次截图耗时, 供上层做节流参考 */
    struct Nemu;
    Nemu* nemu = nullptr;

    std::mutex mutex;    /* 单 handle 串行化 */
    std::mt19937 rng{ std::random_device{}() };
    std::chrono::steady_clock::time_point last_action{};
    bool has_last_action = false;

    struct Shell;
    Shell* shell = nullptr;  /* 常驻 adb shell, 定义在 device.cpp */

    void vsHAL_Device_SetOk()
    {
        status = SONETTE_OK;
        error.clear();
    }

    int32_t u8sHAL_Device_SetError(int32_t code, const std::string& message)
    {
        status = code;
        error = message;
        return code;
    }
};

namespace sonette::internal
{

    /***********************************************************
    * Function:    s32sHAL_Internal_Fail(SonetteInput* input, int32_t code, const std::string& message)
    * comment:     记录错误并返回错误码
    * input:       input指针对象, 状态码, 描述
    * output:      传入的状态码
    ***********************************************************/
    int32_t s32sHAL_Internal_Fail(SonetteInput* input, int32_t code, const std::string& message);

    /***********************************************************
    * Function:    s32sHAL_Internal_Send(SonetteInput* input, const std::string& command, int32_t duration_ms)
    * comment:     下发一条输入命令: 节流 → 发送前检查连接 → 等待退出码，发送后不重放
    * input:       input指针对象, 命令文本(不含换行), 操作预计时长
    * output:      SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_TIMEOUT
    * note:        调用方必须已持有 input->mutex
    ***********************************************************/
    int32_t s32sHAL_Internal_Send(SonetteInput* input, const std::string& command, int32_t duration_ms = 0);

    /***********************************************************
    * Function:    s32sHAL_Internal_ClampAxis(int32_t value, int32_t limit)
    * comment:     坐标收敛到 [0, limit-1]
    * input:       坐标值, 上限(宽或高)
    * output:      收敛后的坐标
    ***********************************************************/
    int32_t s32sHAL_Internal_ClampAxis(int32_t value, int32_t limit);

    /***********************************************************
    * Function:    s32sHAL_Internal_ScaleAxis(int32_t value, int32_t from, int32_t to)
    * comment:     参考坐标 → 设备像素(单轴)
    * input:       坐标值, 源尺寸, 目标尺寸
    * output:      换算后的坐标
    ***********************************************************/
    int32_t s32sHAL_Internal_ScaleAxis(int32_t value, int32_t from, int32_t to);

    /***********************************************************
    * Function:    vsHAL_Internal_RefToDevice(const SonetteInput* input, int32_t ref_x, int32_t ref_y, int32_t* device_x, int32_t* device_y)
    * comment:     参考坐标 → 设备像素(双轴)
    * input:       input指针对象, 参考坐标
    * output:      通过出参返回设备像素
    ***********************************************************/
    void vsHAL_Internal_RefToDevice(const SonetteInput* input, int32_t ref_x, int32_t ref_y, int32_t* device_x, int32_t* device_y);

    /***********************************************************
    * Function:    vsHAL_Internal_PickInBox(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t* out_x, int32_t* out_y)
    * comment:     在框内取中心 60% 的随机点(与 Sonette random_point_in_box 一致)
    * input:       input指针对象, 框的四边
    * output:      通过出参返回随机点
    ***********************************************************/
    void vsHAL_Internal_PickInBox(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t* out_x, int32_t* out_y);

    /***********************************************************
    * Function:    vsHAL_Internal_JitterPoint(SonetteInput* input, int32_t* x, int32_t* y)
    * comment:     叠加 ±jitter 抖动
    * input:       input指针对象, 坐标指针
    * output:      原地修改坐标
    ***********************************************************/
    void vsHAL_Internal_JitterPoint(SonetteInput* input, int32_t* x, int32_t* y);

    /***********************************************************
    * Function:    vsHAL_Internal_SettlePoint(SonetteInput* input, int32_t* x, int32_t* y)
    * comment:     抖动 + 收敛到屏幕内, 一步完成
    * input:       input指针对象, 坐标指针
    * output:      原地修改坐标
    ***********************************************************/
    void vsHAL_Internal_SettlePoint(SonetteInput* input, int32_t* x, int32_t* y);

    /***********************************************************
    * Function:    u8sHAL_Internal_WithReady(SonetteHandle handle, Function&& function)
    * comment:     公共入口: 校验 handle / 就绪状态并加锁
    * input:       handle, 具体动作的 lambda
    * output:      错误码, 或 lambda 的返回值
    * note:        handle 为空返回 SONETTE_ERR_INVALID_ARG; 未就绪返回 SONETTE_ERR_STATE
    ***********************************************************/
    template <typename Function>
    int32_t u8sHAL_Internal_WithReady(SonetteHandle handle, Function&& function)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        if (input == nullptr)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        if (!input->ready)
        {
            return input->u8sHAL_Device_SetError(SONETTE_ERR_STATE, input->error.empty() ? "控制器未就绪" : input->error);
        }
        return function(input);
    }

}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_INTERNAL_DEVICE_H__ */
