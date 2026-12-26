/*********************************************************************************
 * File:    adb_capture.cpp
 * Brief:   ADB 二进制截图，分别解码 PNG 与 RAW 帧
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <string>
/* User */
#include "capture/capture_backend.h"
#include "common/image.h"
#include "device/controller.h"
#include "transport/adb_client.h"

/********************************static functions********************************/
namespace
{
    constexpr uint32_t u32sHAL_Capture_TimeoutMs = 8000;
}   /* namespace */

/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function:    s32sHAL_Capture_Png(SonetteInput* input)
    * comment:     MAA 的 Encode 通道: adb exec-out screencap -p → WIC 解码
    * input:       input-写入 BGR 帧与尺寸的控制器
    * output:      SONETTE_OK 或错误码
    * note:        用 exec-out 而不是 shell: 后者会分配 PTY, Windows 上可能把 LF 翻成 CRLF 破坏 PNG
    ***********************************************************/
    int32_t s32sHAL_Capture_Png(SonetteInput* input)
    {
        std::string png;
        std::string error;
        const int32_t exit_code = s32sHAL_Adb_Run(
            input->adb, L"exec-out screencap -p", u32sHAL_Capture_TimeoutMs, png, error, true);

        if (exit_code < 0)
        {
            return input->s32sHAL_Device_SetError(exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "截图命令失败: " + error);
        }
        if (exit_code != 0)
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, "adb screencap -p 返回 " + std::to_string(exit_code));
        }
        if (png.size() < 8)
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO,
                "截图数据为空或过短(" + std::to_string(png.size()) + " 字节), 设备可能已断开");
        }

        int32_t width = 0;
        int32_t height = 0;
        if (!sonette::internal::bsHAL_Image_DecodePng(
                reinterpret_cast<const uint8_t*>(png.data()), png.size(), &width, &height,
                &input->capture.bgr))
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO,
                "PNG 解码失败(" + std::to_string(png.size()) + " 字节, PNG 魔数不匹配?)");
        }
        input->capture.width = width;
        input->capture.height = height;
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Capture_Png" */

    /***********************************************************
    * Function:    s32sHAL_Capture_Raw(SonetteInput* input)
    * comment:     MAA 的 Raw 通道: adb exec-out screencap(不带 -p) → 解析原始帧头
    * input:       input-写入 BGR 帧与尺寸的控制器
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Capture_Raw(SonetteInput* input)
    {
        std::string raw;
        std::string error;
        const int32_t exit_code = s32sHAL_Adb_Run(
            input->adb, L"exec-out screencap", u32sHAL_Capture_TimeoutMs, raw, error, true);

        if (exit_code < 0)
        {
            return input->s32sHAL_Device_SetError(exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "原始截图命令失败: " + error);
        }
        if (exit_code != 0)
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, "adb screencap 返回 " + std::to_string(exit_code));
        }

        int32_t width = 0;
        int32_t height = 0;
        if (!sonette::internal::bsHAL_Image_DecodeRawScreencap(
                reinterpret_cast<const uint8_t*>(raw.data()), raw.size(), &width, &height,
                &input->capture.bgr))
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, "原始帧解析失败(头格式或像素格式不认识)");
        }
        /* 横竖屏切换时帧尺寸可能与 wm size 不同，交由截图管理器统一更新。 */
        input->capture.width = width;
        input->capture.height = height;
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Capture_Raw" */
}   /* namespace sonette::internal */
