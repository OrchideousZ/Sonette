/*********************************************************************************
 * File:    swipe.cpp
 * Brief:   滑动动作
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include "interface.h"
#include "internal/device.h"

/********************************************************************************/
/********************************static functions********************************/
/********************************************************************************/
namespace
{
    using sonette::internal::u8sHAL_Internal_ClampAxis;
    using sonette::internal::vsHAL_Internal_RefToDevice;
    using sonette::internal::u8sHAL_Internal_Send;
    using sonette::internal::vsHAL_Internal_SettlePoint;
    using sonette::internal::u8sHAL_Internal_WithReady;
    /***********************************************************
    * Function:    u8sHAL_Swipe_Swipe(SonetteInput* input, int x1, int y1, int x2, int y2, int duration_ms)
    * comment:     滑动
    * input:       input指针对象, 起止坐标, duration_ms时长
    * output:      SONETTE_OK / SONETTE_ERR_IO
    ***********************************************************/
    int u8sHAL_Swipe_Swipe(
        SonetteInput* input,
        int x1, int y1, int x2, int y2,
        int duration_ms)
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

        int duration = duration_ms > 0 ? duration_ms : 300;
        duration = static_cast<int>(std::lround(static_cast<double>(duration) * input->swipe_duration_scale));
        duration = (std::max)(duration, 1);

        return u8sHAL_Internal_Send(
            input, "input swipe " + std::to_string(x1) + " " + std::to_string(y1) + " " + std::to_string(x2) + " " +
                       std::to_string(y2) + " " + std::to_string(duration), duration
            );
    }
}   /* namespace */

/********************************************************************************/
/********************************public interface********************************/
/********************************************************************************/
extern "C"
{
    /***********************************************************
    * Function:    u8gHAL_Swipe_Swipe(SonetteHandle handle, int x1, int y1, int x2, int y2, int duration_ms)
    * comment:     设备像素坐标下的滑动
    * input:       handle句柄, 起止坐标(设备像素), duration_ms时长
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int u8gHAL_Swipe_Swipe(
        SonetteHandle handle,
        int x1, int y1, int x2, int y2,
        int duration_ms)
    {
        return u8sHAL_Internal_WithReady(
            handle, [=](SonetteInput* input) { return u8sHAL_Swipe_Swipe(input, x1, y1, x2, y2, duration_ms); });
    }

    /***********************************************************
    * Function:    u8gHAL_Swipe_Swipe_Ref(SonetteHandle handle, int x1, int y1, int x2, int y2, int duration_ms)
    * comment:     参考坐标下的滑动
    * input:       handle句柄, 起止坐标(参考坐标), duration_ms时长
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int u8gHAL_Swipe_Swipe_Ref(
        SonetteHandle handle,
        int x1, int y1, int x2, int y2,
        int duration_ms)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            int dx1 = 0;
            int dy1 = 0;
            int dx2 = 0;
            int dy2 = 0;
            vsHAL_Internal_RefToDevice(input, x1, y1, &dx1, &dy1);
            vsHAL_Internal_RefToDevice(input, x2, y2, &dx2, &dy2);
            return u8sHAL_Swipe_Swipe(input, dx1, dy1, dx2, dy2, duration_ms);
        });
    }

    /***********************************************************
    * Function:    u8gHAL_Swipe_SwipeVector(SonetteHandle handle, int x, int y, int dx, int dy, int duration_ms)
    * comment:     相对滑动
    * input:       handle句柄, 起点坐标, 向量(dx/dy), duration_ms时长
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int u8gHAL_Swipe_SwipeVector(
        SonetteHandle handle,
        int x, int y,
        int dx, int dy,
        int duration_ms)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            /* 起点先收敛进屏幕, 再按向量算终点, 避免向量把终点带出边界后比例失真 */
            const int start_x = u8sHAL_Internal_ClampAxis(x, input->device_width);
            const int start_y = u8sHAL_Internal_ClampAxis(y, input->device_height);
            return u8sHAL_Swipe_Swipe(input, start_x, start_y, start_x + dx, start_y + dy, duration_ms);
        });
    }
}   /* extern C */
