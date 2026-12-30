/*********************************************************************************
 * File     : click.cpp
 * Brief    : 点击与长按动作
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous
 * Date     : 26/12/30
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
/* User */
#include "input/actions.h"
#include "input/adb_input.h"
#include "device/controller.h"
#include "device/coordinate.h"

/********************************static functions********************************/
/* null */


/********************************global interface********************************/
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
        int32_t x, int32_t y)
    {
        vsHAL_Coordinate_SettlePoint(input, &x, &y);
        return s32sHAL_Input_Send(input, "input tap " + std::to_string(x) + " " + std::to_string(y));
    }   /* end of function "s32sHAL_Click_TapPoint" */

    /***********************************************************
    * Function  : s32sHAL_Click_TapBox(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    * comment   : 点击一个框: 取框内中心60%范围的随机点
    * input     : input-已加锁的控制器，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标
    * output    : SONETTE_OK、SONETTE_ERR_IO 或 SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Click_TapBox(
        SonetteInput* input,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    {
        int32_t x = 0;
        int32_t y = 0;
        vsHAL_Coordinate_PickInBox(input, x1, y1, x2, y2, &x, &y);
        vsHAL_Coordinate_SettlePoint(input, &x, &y);
        return s32sHAL_Input_Send(input, "input tap " + std::to_string(x) + " " + std::to_string(y));
    }   /* end of function "s32sHAL_Click_TapBox" */

    /***********************************************************
    * Function  : s32sHAL_Click_LongPress(SonetteInput* input, int32_t x, int32_t y, int32_t duration_ms)
    * comment   : 长按
    * input     : input-已加锁的控制器，x-横坐标，y-纵坐标，duration_ms-时长毫秒数
    * output    : SONETTE_OK、SONETTE_ERR_IO 或 SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Click_LongPress(
        SonetteInput* input,
        int32_t x, int32_t y,
        int32_t duration_ms)
    {
        x = s32sHAL_Coordinate_ClampAxis(x, input->device_width);
        y = s32sHAL_Coordinate_ClampAxis(y, input->device_height);
        const int32_t duration = duration_ms > 0 ? duration_ms : 1;

        return s32sHAL_Input_Send(
            input, "input swipe " + std::to_string(x) + " " + std::to_string(y) + " " + std::to_string(x) + " " +
                    std::to_string(y) + " " + std::to_string(duration), duration
            );
    }   /* end of function "s32sHAL_Click_LongPress" */
}   /* namespace sonette::internal */
/* end of file "click.cpp" */