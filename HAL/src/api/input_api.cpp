/*********************************************************************************
 * File:    input_api.cpp
 * Brief:   输入策略、点击、长按与滑动接口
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
#include "input/actions.h"
#include "device/coordinate.h"

/********************************global interface********************************/
using sonette::internal::s32sHAL_Click_LongPress;
using sonette::internal::s32sHAL_Click_TapBox;
using sonette::internal::s32sHAL_Click_TapPoint;
using sonette::internal::s32sHAL_Coordinate_ClampAxis;
using sonette::internal::s32sHAL_Device_WithReady;
using sonette::internal::s32sHAL_Swipe_Swipe;
using sonette::internal::vsHAL_Coordinate_RefToDevice;

extern "C"
{
    /***********************************************************
    * Function:    s32gHAL_Device_SetHumanize(SonetteHandle handle, int32_t enable, int32_t jitter_px)
    * comment:     拟人化开关与抖动半径(默认开启, ±2px)
    * input:       handle-控制器句柄，enable-非零时启用拟人化，jitter_px-抖动半径
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_SetHumanize(
        SonetteHandle handle,
        int32_t enable, int32_t jitter_px)
    {
        auto* input = handle;
        if (input == nullptr || jitter_px < 0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->humanize = enable != 0;
        input->jitter = jitter_px;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32gHAL_Device_SetHumanize" */

    /***********************************************************
    * Function:    s32gHAL_Device_SetMinInterval(SonetteHandle handle, int32_t milliseconds)
    * comment:     两次动作之间的最小间隔
    * input:       handle-控制器句柄，milliseconds-间隔毫秒数，零表示不限
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_SetMinInterval(SonetteHandle handle, int32_t milliseconds)
    {
        auto* input = handle;
        if (input == nullptr || milliseconds < 0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->min_interval_ms = milliseconds;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32gHAL_Device_SetMinInterval" */

    /***********************************************************
    * Function:    s32gHAL_Device_SetSwipeMinDistance(SonetteHandle handle, int32_t pixels)
    * comment:     滑动端点距离下限, 小于该值不下发(默认 10)
    * input:       handle-控制器句柄，pixels-最短距离像素数
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_SetSwipeMinDistance(SonetteHandle handle, int32_t pixels)
    {
        auto* input = handle;
        if (input == nullptr || pixels < 0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->swipe_min_distance = pixels;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32gHAL_Device_SetSwipeMinDistance" */

    /***********************************************************
    * Function:    s32gHAL_Device_SetSwipeDurationScale(SonetteHandle handle, double scale)
    * comment:     滑动时长倍率(默认 2.5, adb 的 input swipe 需要放慢才生效)
    * input:       handle-控制器句柄，scale-时长倍率，范围 (0, 100]
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_SetSwipeDurationScale(SonetteHandle handle, double scale)
    {
        auto* input = handle;
        if (input == nullptr || !(scale > 0.0) || scale > 100.0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->swipe_duration_scale = scale;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32gHAL_Device_SetSwipeDurationScale" */

    /***********************************************************
    * Function:    s32gHAL_Click_TapPoint(SonetteHandle handle, int32_t x, int32_t y)
    * comment:     点击设备像素坐标(叠加 ±jitter 抖动)
    * input:       handle-控制器句柄，x-横坐标，y-纵坐标
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_TapPoint(
        SonetteHandle handle,
        int32_t x, int32_t y)
    {
        return s32sHAL_Device_WithReady(handle, [x, y](SonetteInput* input) { return s32sHAL_Click_TapPoint(input, x, y); });
    }   /* end of function "s32gHAL_Click_TapPoint" */

    /***********************************************************
    * Function:    s32gHAL_Click_TapBox(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    * comment:     点击框内(中心 60% 随机点 + 抖动), 语义同 Sonette 的 click(box)
    * input:       handle-控制器句柄，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_TapBox(
        SonetteHandle handle,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    {
        return s32sHAL_Device_WithReady(handle, [=](SonetteInput* input) { return s32sHAL_Click_TapBox(input, x1, y1, x2, y2); });
    }   /* end of function "s32gHAL_Click_TapBox" */

    /***********************************************************
    * Function:    s32gHAL_Click_TapPoint_Ref(SonetteHandle handle, int32_t x, int32_t y)
    * comment:     点击参考坐标(1920x1080)
    * input:       handle-控制器句柄，x-横坐标，y-纵坐标
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_TapPoint_Ref(
        SonetteHandle handle,
        int32_t x, int32_t y)
    {
        return s32sHAL_Device_WithReady(handle, [x, y](SonetteInput* input) {
            /* 实际坐标 */
            int32_t device_x = 0;
            int32_t device_y = 0;
            /* 换算为实际坐标 */
            vsHAL_Coordinate_RefToDevice(input, x, y, &device_x, &device_y);
            /* 点击 */
            return s32sHAL_Click_TapPoint(input, device_x, device_y);
        });
    }   /* end of function "s32gHAL_Click_TapPoint_Ref" */

    /***********************************************************
    * Function:    s32gHAL_Click_TapBox_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    * comment:     点击参考坐标下的框
    * input:       handle-控制器句柄，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_TapBox_Ref(
        SonetteHandle handle,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    {
        return s32sHAL_Device_WithReady(handle, [=](SonetteInput* input) {
            /* 实际坐标 */
            int32_t dx1 = 0;
            int32_t dy1 = 0;
            int32_t dx2 = 0;
            int32_t dy2 = 0;
            /* 换算为实际坐标 */
            vsHAL_Coordinate_RefToDevice(input, x1, y1, &dx1, &dy1);
            vsHAL_Coordinate_RefToDevice(input, x2, y2, &dx2, &dy2);
            /* 点击 */
            return s32sHAL_Click_TapBox(input, dx1, dy1, dx2, dy2);
        });
    }   /* end of function "s32gHAL_Click_TapBox_Ref" */

    /***********************************************************
    * Function:    s32gHAL_Click_LongPress(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms)
    * comment:     长按设备像素坐标(用起终点相同的 swipe 实现)
    * input:       handle-控制器句柄，x-横坐标，y-纵坐标，duration_ms-时长毫秒数
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_LongPress(
        SonetteHandle handle,
        int32_t x, int32_t y,
        int32_t duration_ms)
    {
        return s32sHAL_Device_WithReady(handle, [=](SonetteInput* input) { return s32sHAL_Click_LongPress(input, x, y, duration_ms); });
    }   /* end of function "s32gHAL_Click_LongPress" */

    /***********************************************************
    * Function:    s32gHAL_Click_LongPress_Ref(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms)
    * comment:     长按参考坐标
    * input:       handle-控制器句柄，x-横坐标，y-纵坐标，duration_ms-时长毫秒数
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_LongPress_Ref(
        SonetteHandle handle,
        int32_t x, int32_t y,
        int32_t duration_ms)
    {
        return s32sHAL_Device_WithReady(handle, [=](SonetteInput* input) {
            /* 实际坐标 */
            int32_t device_x = 0;
            int32_t device_y = 0;
            /* 换算为实际坐标 */
            vsHAL_Coordinate_RefToDevice(input, x, y, &device_x, &device_y);
            /* 点击 */
            return s32sHAL_Click_LongPress(input, device_x, device_y, duration_ms);
        });
    }   /* end of function "s32gHAL_Click_LongPress_Ref" */

    /***********************************************************
    * Function:    s32gHAL_Swipe_Swipe(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
    * comment:     滑动(时长乘 swipe_duration_scale, 端点距离过短则不下发)
    * input:       handle-控制器句柄，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标，duration_ms-时长毫秒数
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Swipe_Swipe(
        SonetteHandle handle,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2,
        int32_t duration_ms)
    {
        return s32sHAL_Device_WithReady(
            handle, [=](SonetteInput* input) { return s32sHAL_Swipe_Swipe(input, x1, y1, x2, y2, duration_ms); });
    }   /* end of function "s32gHAL_Swipe_Swipe" */

    /***********************************************************
    * Function:    s32gHAL_Swipe_Swipe_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t duration_ms)
    * comment:     参考坐标下的滑动
    * input:       handle-控制器句柄，x1-第一点横坐标，y1-第一点纵坐标，x2-第二点横坐标，y2-第二点纵坐标，duration_ms-时长毫秒数
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Swipe_Swipe_Ref(
        SonetteHandle handle,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2,
        int32_t duration_ms)
    {
        return s32sHAL_Device_WithReady(handle, [=](SonetteInput* input) {
            int32_t dx1 = 0;
            int32_t dy1 = 0;
            int32_t dx2 = 0;
            int32_t dy2 = 0;
            vsHAL_Coordinate_RefToDevice(input, x1, y1, &dx1, &dy1);
            vsHAL_Coordinate_RefToDevice(input, x2, y2, &dx2, &dy2);
            return s32sHAL_Swipe_Swipe(input, dx1, dy1, dx2, dy2, duration_ms);
        });
    }   /* end of function "s32gHAL_Swipe_Swipe_Ref" */

    /***********************************************************
    * Function:    s32gHAL_Swipe_SwipeVector(SonetteHandle handle, int32_t x, int32_t y, int32_t dx, int32_t dy, int32_t duration_ms)
    * comment:     相对滑动: 从 (x, y) 起按向量 (dx, dy) 滑动, 常用于翻页/拖拽
    * input:       handle-控制器句柄，x-横坐标，y-纵坐标，dx-横向位移，dy-纵向位移，duration_ms-时长毫秒数
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Swipe_SwipeVector(
        SonetteHandle handle,
        int32_t x, int32_t y,
        int32_t dx, int32_t dy,
        int32_t duration_ms)
    {
        return s32sHAL_Device_WithReady(handle, [=](SonetteInput* input) {
            /* 起点先收敛进屏幕, 再按向量算终点, 避免向量把终点带出边界后比例失真 */
            const int32_t start_x = s32sHAL_Coordinate_ClampAxis(x, input->device_width);
            const int32_t start_y = s32sHAL_Coordinate_ClampAxis(y, input->device_height);
            return s32sHAL_Swipe_Swipe(input, start_x, start_y, start_x + dx, start_y + dy, duration_ms);
        });
    }   /* end of function "s32gHAL_Swipe_SwipeVector" */
}   /* extern "C" */
