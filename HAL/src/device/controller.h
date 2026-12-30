/*********************************************************************************
 * File     : controller.h
 * Brief    : 单设备控制器、生命周期与就绪检查
 * Language : CPP
 * Model    : Sonette
 * Version  : Ver0.00
 * Author   : Orchideous
 * Date     : 26/12/30
*********************************************************************************/
#ifndef __SONETTE_HAL_DEVICE_CONTROLLER_H__
#define __SONETTE_HAL_DEVICE_CONTROLLER_H__

/*************************************include************************************/
/* Standard */
#include <chrono>
#include <cstdint>
#include <mutex>
#include <random>
/* User */
#include "sonette/device.h"
#include "capture/capture_state.h"
#include "transport/adb_shell.h"

/* 每个句柄独占会话、帧缓存与随机数状态，控制器操作由mutex串行化 */
struct SonetteInput
{
    sonette::internal::AdbTarget adb;
    sonette::internal::ShellPtr shell{nullptr, sonette::internal::vsHAL_Shell_Destroy};
    sonette::internal::CaptureState capture;

    int32_t device_width = 1280;
    int32_t device_height = 720;
    int32_t reference_width = 1920;
    int32_t reference_height = 1080;

    bool humanize = true;
    int32_t jitter = 2;
    int32_t min_interval_ms = 0;
    int32_t swipe_min_distance = 10;
    double swipe_duration_scale = 2.5;
    std::mt19937 rng{std::random_device{}()};
    std::chrono::steady_clock::time_point last_action{};
    bool has_last_action = false;

    std::mutex mutex;
    bool ready = false;
    int32_t status = SONETTE_OK;
    std::string error;

    /***********************************************************
    * Function  : vsHAL_Device_SetOk()
    * comment   : 清除上一次错误
    * input     : 无
    * output    : 无
    ***********************************************************/
    void vsHAL_Device_SetOk()
    {
        status = SONETTE_OK;
        error.clear();
    }   /* end of function "vsHAL_Device_SetOk" */

    /***********************************************************
    * Function  : s32sHAL_Device_SetError(int32_t code, const std::string& message)
    * comment   : 保存失败状态与描述
    * input     : code-状态码，message-错误描述
    * output    : 传入的状态码
    ***********************************************************/
    int32_t s32sHAL_Device_SetError(int32_t code, const std::string& message)
    {
        status = code;
        error = message;
        return code;
    }   /* end of function "s32sHAL_Device_SetError" */
};


/************************************functions***********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : psHAL_Device_Create(const char* serial, const char* adb_path)
    * comment   : 初始化控制器，保留失败句柄供调用方查询原因
    * input     : serial-设备序列号，可为空，adb_path-程序路径，可为空
    * output    : 控制器句柄，内存不足时为空
    ***********************************************************/
    SonetteHandle psHAL_Device_Create(const char* serial, const char* adb_path);

    /***********************************************************
    * Function  : vsHAL_Device_Destroy(SonetteHandle handle)
    * comment   : 停止接收动作并释放控制器独占资源
    * input     : handle-控制器句柄，允许为空
    * output    : 无
    ***********************************************************/
    void vsHAL_Device_Destroy(SonetteHandle handle);

    /***********************************************************
    * Function  : s32sHAL_Device_WithReady(SonetteHandle handle, Function&& function)
    * comment   : 校验句柄，持锁执行设备操作
    * input     : handle-控制器句柄，function-持锁期间执行的动作
    * output    : 句柄或状态错误码，或动作返回值
    ***********************************************************/
    template <typename Function>
    int32_t s32sHAL_Device_WithReady(SonetteHandle handle, Function&& function)
    {
        /* 句柄指向的控制器在整个动作期间由调用方保持存活。 */
        auto* input = handle;
        if (input == nullptr)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        if (!input->ready)
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_STATE, input->error.empty() ? "控制器未就绪" : input->error);
        }
        return function(input);
    }   /* end of function "s32sHAL_Device_WithReady" */
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_DEVICE_CONTROLLER_H__ */
/* end of file "controller.h" */