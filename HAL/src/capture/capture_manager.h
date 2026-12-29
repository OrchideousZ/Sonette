/*********************************************************************************
 * File     : capture_manager.h
 * Brief    : 截图选路与交付
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous
 * Date     : 26/12/29
*********************************************************************************/
#ifndef __SONETTE_HAL_CAPTURE_CAPTURE_MANAGER_H__
#define __SONETTE_HAL_CAPTURE_CAPTURE_MANAGER_H__

/*************************************include************************************/
/* Standard */
#include <cstdint>
/* User */
#include "sonette/device.h"


/************************************functions***********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : s32sHAL_Capture_Frame(SonetteInput* input, uint8_t* out_bgr,
    *                                           int32_t capacity, int32_t* out_width, int32_t* out_height)
    * comment   : 选路 → 截一帧 → 按需拷贝给调用方
    * input     : input-已加锁的控制器，out_bgr-BGR 输出缓冲区，可为空，capacity-字节容量，out_width-帧宽输出指针，out_height-帧高输出指针
    * output    : SONETTE_OK / SONETTE_ERR_BUFFER(容量不足) / 其它错误码
    ***********************************************************/
    int32_t s32sHAL_Capture_Frame(
        SonetteInput* input, uint8_t* out_bgr, int32_t capacity, int32_t* out_width, int32_t* out_height);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_CAPTURE_CAPTURE_MANAGER_H__ */
/* end of file "capture_manager.h" */