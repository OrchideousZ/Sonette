/*********************************************************************************
 * File     : actions.h
 * Brief    : 设备像素坐标下的输入动作
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous
 * Date     : 26/12/30
*********************************************************************************/
#ifndef __SONETTE_HAL_INPUT_ACTIONS_H__
#define __SONETTE_HAL_INPUT_ACTIONS_H__

/*************************************include************************************/
/* Standard */
#include <cstdint>
/* User */
#include "sonette/device.h"

/************************************functions***********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : s32sHAL_Click_TapPoint(SonetteInput* input, int32_t x, int32_t y)
    * comment   : 点击单个设备像素点
    * input     : input-已加锁的控制器，x-横坐标，y-纵坐标
    * output    : SONETTE_OK、SONETTE_ERR_IO 或 SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Click_TapPoint(
        SonetteInput* input,
        int32_t x, int32_t y);

    /***********************************************************
    * Function  : s32sHAL_Click_TapBox(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    * comment   : 点击一个框: 取框内中心60%范围的随机点
    * input     : input-已加锁的控制器，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标
    * output    : SONETTE_OK、SONETTE_ERR_IO 或 SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Click_TapBox(
        SonetteInput* input,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2);

    /***********************************************************
    * Function  : s32sHAL_Click_LongPress(SonetteInput* input, int32_t x, int32_t y, int32_t duration_ms)
    * comment   : 长按
    * input     : input-已加锁的控制器，x-横坐标，y-纵坐标，duration_ms-时长毫秒数
    * output    : SONETTE_OK、SONETTE_ERR_IO 或 SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Click_LongPress(
        SonetteInput* input,
        int32_t x, int32_t y,
        int32_t duration_ms);

    /***********************************************************
    * Function  : s32sHAL_Swipe_Swipe(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
    * comment   : 滑动
    * input     : input-已加锁的控制器，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标，duration_ms-时长毫秒数
    * output    : SONETTE_OK、SONETTE_ERR_IO 或 SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Swipe_Swipe(
        SonetteInput* input,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2,
        int32_t duration_ms);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_INPUT_ACTIONS_H__ */
/* end of file "actions.h" */