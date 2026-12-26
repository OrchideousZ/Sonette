/*********************************************************************************
 * File:    capture_api.cpp
 * Brief:   截图和通道配置接口
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <cstdint>
/* User */
#include "sonette/device.h"
#include "device/controller.h"
#include "capture/capture_manager.h"

/********************************global interface********************************/
using sonette::internal::s32sHAL_Capture_Frame;
using sonette::internal::s32sHAL_Device_WithReady;

extern "C"
{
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
        int32_t* out_height)
    {
        return s32sHAL_Device_WithReady(handle, [=](SonetteInput* input) {
            return s32sHAL_Capture_Frame(input, out_bgr, capacity, out_width, out_height);
        });
    }   /* end of function "s32gHAL_Device_Screencap" */

    /***********************************************************
    * Function:    s32gHAL_Device_SetScreencapMethod(SonetteHandle handle, int32_t method)
    * comment:     指定截图通道; SONETTE_CAPTURE_AUTO 表示下次截图时实测选最快
    * input:       handle-控制器句柄，method-截图通道
    * output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_SetScreencapMethod(SonetteHandle handle, int32_t method)
    {
        auto* input = handle;
        if (input == nullptr || method < SONETTE_CAPTURE_AUTO || method > SONETTE_CAPTURE_NEMU)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->capture.method = method;
        input->capture.resolved = false; /* 重新选路 */
        if (method != SONETTE_CAPTURE_AUTO)
        {
            input->capture.active_method = method;
        }
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32gHAL_Device_SetScreencapMethod" */

    /***********************************************************
    * Function:    s32gHAL_Device_GetScreencapMethod(SonetteHandle handle)
    * comment:     当前实际使用的截图通道
    * input:       handle-控制器句柄
    * output:      实际通道编号，初始值为 PNG，空句柄返回 SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_GetScreencapMethod(SonetteHandle handle)
    {
        auto* input = handle;
        return input != nullptr ? input->capture.active_method : SONETTE_ERR_INVALID_ARG;
    }   /* end of function "s32gHAL_Device_GetScreencapMethod" */

    /***********************************************************
    * Function:    s32gHAL_Device_GetScreencapCost(SonetteHandle handle)
    * comment:     上次截图耗时(毫秒), 供上层做截图节流
    * input:       handle-控制器句柄
    * output:      毫秒
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_GetScreencapCost(SonetteHandle handle)
    {
        auto* input = handle;
        return input != nullptr ? input->capture.cost_ms : 0;
    }   /* end of function "s32gHAL_Device_GetScreencapCost" */
}   /* extern "C" */
