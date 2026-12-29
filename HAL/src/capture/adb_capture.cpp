/*********************************************************************************
 * File     : adb_capture.cpp
 * Brief    : ADB 二进制截图，解码PNG与RAW帧
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous
 * Date     : 26/12/29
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
    /* 截图超时时间 */
    constexpr uint32_t u32sHAL_Capture_TimeoutMs = 8000;
}   /* namespace */

/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : s32sHAL_Capture_Png(SonetteInput* input)
    * comment   : Encode通道: adb exec-out screencap -p → WIC 解码
    * input     : input-控制器指针
    * output    : SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Capture_Png(SonetteInput* input)
    {
        /* 截图PNG的二进制内容 */
        std::string png;
        /* adb命令执行失败的错误文本 */
        std::string error;
        
        /* 从input读取adb，调用截图后写入input->capture.bgr、input->capture.width、input->capture.height */
        /* 用exec-out而不是shell: shell会分配PTY, Windows上可能把LF翻成CRLF破坏PNG */
        const int32_t exit_code = s32sHAL_Adb_Run(
            input->adb, L"exec-out screencap -p", u32sHAL_Capture_TimeoutMs, png, error, true);

        /* 命令执行层失败 */
        if (exit_code < 0)
        {
            return input->s32sHAL_Device_SetError(exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "截图命令失败: " + error);
        }
        /* 命令执行成功，但是设备端命令返回非零退出码 */
        if (exit_code != 0)
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, "adb screencap -p 返回 " + std::to_string(exit_code));
        }
        /* exit_code=0，adb命令执行成功 */

        /* 快速检查PNG数据是否过短 */
        if (png.size() < 8)
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO,
                "截图数据为空或过短(" + std::to_string(png.size()) + " 字节), 设备可能已断开");
        }

        /* 解码后的图像宽高 */
        int32_t width = 0;
        int32_t height = 0;
        /* 解码PNG */
        if (!sonette::internal::bsHAL_Image_DecodePng(
                reinterpret_cast<const uint8_t*>(png.data()), png.size(), &width, &height,
                &input->capture.bgr))
        {
            /* 解码失败 */
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO,
                "PNG 解码失败(" + std::to_string(png.size()) + " 字节, PNG 魔数不匹配?)");
        }
        /* 把解码得到的真实帧尺寸写回控制器 */
        input->capture.width = width;
        input->capture.height = height;
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Capture_Png" */

    /***********************************************************
    * Function  : s32sHAL_Capture_Raw(SonetteInput* input)
    * comment   : Raw通道: adb exec-out screencap(不带 -p) → 解析原始帧头
    * input     : input-控制器指针
    * output    : SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Capture_Raw(SonetteInput* input)
    {
        /* 原始截图字节流 */
        std::string raw;
        /* adb命令执行失败的错误文本 */
        std::string error;

        /* 从input读取adb，调用截图后写入input->capture.bgr、input->capture.width、input->capture.height */
        const int32_t exit_code = s32sHAL_Adb_Run(
            input->adb, L"exec-out screencap", u32sHAL_Capture_TimeoutMs, raw, error, true);

        /* 命令执行层失败 */
        if (exit_code < 0)
        {
            return input->s32sHAL_Device_SetError(exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "原始截图命令失败: " + error);
        }
        /* 命令执行成功，但是设备端命令返回非零退出码 */
        if (exit_code != 0)
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, "adb screencap 返回 " + std::to_string(exit_code));
        }
        /* exit_code=0，adb命令执行成功 */

        /* 解码后的图像宽高 */
        int32_t width = 0;
        int32_t height = 0;
        /* 解码RAW */
        if (!sonette::internal::bsHAL_Image_DecodeRawScreencap(
                reinterpret_cast<const uint8_t*>(raw.data()), raw.size(), &width, &height,
                &input->capture.bgr))
        {
            /* 解码失败 */
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, "原始帧解析失败(头格式或像素格式不认识)");
        }
        /* 横竖屏切换时帧尺寸可能与 wm size 不同，交由截图管理器统一更新。 */
        input->capture.width = width;
        input->capture.height = height;
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Capture_Raw" */
}   /* namespace sonette::internal */
/* end of file "adb_capture.cpp" */