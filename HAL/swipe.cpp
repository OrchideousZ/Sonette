/*********************************************************************************
 * File:    swipe.cpp
 * Brief:   滑动动作
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <cstdint>
/* User */
#include "interface.h"
#include "internal/device.h"

/********************************static functions********************************/
namespace
{
    using sonette::internal::s32sHAL_Internal_ClampAxis;
    using sonette::internal::vsHAL_Internal_RefToDevice;
    using sonette::internal::s32sHAL_Internal_Send;
    using sonette::internal::vsHAL_Internal_SettlePoint;
    using sonette::internal::u8sHAL_Internal_WithReady;
    /***********************************************************
    * Function:    s32sHAL_Swipe_Swipe(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
    * comment:     滑动
    * input:       input-指针对象, 起止坐标, duration_ms-时长
    * output:      SONETTE_OK / SONETTE_ERR_IO
    ***********************************************************/
    int32_t s32sHAL_Swipe_Swipe(
        SonetteInput* input,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2,
        int32_t duration_ms)
    {
        vsHAL_Internal_SettlePoint(input, &x1, &y1);
        vsHAL_Internal_SettlePoint(input, &x2, &y2);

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

        return s32sHAL_Internal_Send(
            input, "input swipe " + std::to_string(x1) + " " + std::to_string(y1) + " " + std::to_string(x2) + " " +
                       std::to_string(y2) + " " + std::to_string(duration), duration
            );
    }
}   /* namespace */


/********************************golbal interface********************************/
extern "C"
{
    /***********************************************************
    * Function:    s32gHAL_Swipe_Swipe(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
    * comment:     设备像素坐标下的滑动
    * input:       handle-句柄, 起止坐标(设备像素), duration_ms-时长
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Swipe_Swipe(
        SonetteHandle handle,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2,
        int32_t duration_ms)
    {
        return u8sHAL_Internal_WithReady(
            handle, [=](SonetteInput* input) { return s32sHAL_Swipe_Swipe(input, x1, y1, x2, y2, duration_ms); });
    }

    /***********************************************************
    * Function:    s32gHAL_Swipe_Swipe_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
    * comment:     参考坐标下的滑动
    * input:       handle-句柄, 起止坐标(参考坐标), duration_ms-时长
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Swipe_Swipe_Ref(
        SonetteHandle handle,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2,
        int32_t duration_ms)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            int32_t dx1 = 0;
            int32_t dy1 = 0;
            int32_t dx2 = 0;
            int32_t dy2 = 0;
            vsHAL_Internal_RefToDevice(input, x1, y1, &dx1, &dy1);
            vsHAL_Internal_RefToDevice(input, x2, y2, &dx2, &dy2);
            return s32sHAL_Swipe_Swipe(input, dx1, dy1, dx2, dy2, duration_ms);
        });
    }

    /***********************************************************
    * Function:    s32gHAL_Swipe_SwipeVector(SonetteHandle handle, int32_t x, int32_t y, int32_t dx, int32_t dy, int32_t duration_ms)
    * comment:     相对滑动
    * input:       handle-句柄, 起点坐标, 向量(dx/dy), duration_ms-时长
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Swipe_SwipeVector(
        SonetteHandle handle,
        int32_t x, int32_t y,
        int32_t dx, int32_t dy,
        int32_t duration_ms)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            /* 起点先收敛进屏幕, 再按向量算终点, 避免向量把终点带出边界后比例失真 */
            const int32_t start_x = s32sHAL_Internal_ClampAxis(x, input->device_width);
            const int32_t start_y = s32sHAL_Internal_ClampAxis(y, input->device_height);
            return s32sHAL_Swipe_Swipe(input, start_x, start_y, start_x + dx, start_y + dy, duration_ms);
        });
    }
}   /* extern C */
