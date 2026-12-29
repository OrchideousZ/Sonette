/*********************************************************************************
 * File     : capture_backend.h
 * Brief    : 各截图通道写回同一控制器的帧缓存
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous
 * Date     : 26/12/29
*********************************************************************************/
#ifndef __SONETTE_HAL_CAPTURE_CAPTURE_BACKEND_H__
#define __SONETTE_HAL_CAPTURE_CAPTURE_BACKEND_H__

/*************************************include************************************/
/* Standard */
#include <cstdint>
/* User */
#include "sonette/device.h"


/************************************functions***********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : s32sHAL_Capture_Png(SonetteInput* input)
    * comment   : Encode通道: adb exec-out screencap -p → WIC 解码
    * input     : input-写入 BGR 帧与尺寸的控制器
    * output    : SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Capture_Png(SonetteInput* input);

    /***********************************************************
    * Function  : s32sHAL_Capture_Raw(SonetteInput* input)
    * comment   : Raw通道: adb exec-out screencap(不带 -p) → 解析原始帧头
    * input     : input-写入 BGR 帧与尺寸的控制器
    * output    : SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Capture_Raw(SonetteInput* input);

    /***********************************************************
    * Function  : s32sHAL_Capture_Nemu(SonetteInput* input)
    * comment   : 通过MuMu IPC截图并翻转为顶向下的 BGR
    * input     : input-持有会话、帧缓存和尺寸的控制器
    * output    : SONETTE_OK 或 SONETTE_ERR_IO
    ***********************************************************/
    int32_t s32sHAL_Capture_Nemu(SonetteInput* input);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_CAPTURE_CAPTURE_BACKEND_H__ */
/* end of file "capture_backend.h" */