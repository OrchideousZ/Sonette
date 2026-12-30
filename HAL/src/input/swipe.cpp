/*********************************************************************************
 * File     : swipe.cpp
 * Brief    : 滑动距离过滤与时长换算
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous(feat.DeepSeek V4.1-Flash-1017)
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
    * Function  : s32sHAL_Swipe_Swipe(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
    * comment   : 滑动
    * input     : input-已加锁的控制器，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标，duration_ms-时长毫秒数
    * output    : SONETTE_OK、SONETTE_ERR_IO 或 SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Swipe_Swipe(
        SonetteInput* input,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2,
        int32_t duration_ms)
    {
        vsHAL_Coordinate_SettlePoint(input, &x1, &y1);
        vsHAL_Coordinate_SettlePoint(input, &x2, &y2);

        /* 距离过短的滑动会被游戏当成点击, 宁可不发 */
        const double dx = static_cast<double>(x2 - x1);
        const double dy = static_cast<double>(y2 - y1);
        if (std::sqrt(dx * dx + dy * dy) < static_cast<double>(input->swipe_min_distance))
        {
            input->vsHAL_Device_SetOk();
            return SONETTE_OK;
        }

        int32_t duration = duration_ms > 0 ? duration_ms : 300;
        duration = static_cast<int32_t>(std::lround(static_cast<double>(duration) * input->swipe_duration_scale));
        duration = (std::max)(duration, 1);

        return s32sHAL_Input_Send(
            input, "input swipe " + std::to_string(x1) + " " + std::to_string(y1) + " " + std::to_string(x2) + " " +
                       std::to_string(y2) + " " + std::to_string(duration), duration
            );
    }   /* end of function "s32sHAL_Swipe_Swipe" */
}   /* namespace sonette::internal */
/* end of file "swipe.cpp" */