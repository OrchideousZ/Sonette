/*********************************************************************************
 * File:    click.cpp
 * Brief:   点击与长按动作
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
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
    using sonette::internal::u8sHAL_Internal_WithReady;
    /***********************************************************
    * Function:    s32sHAL_Click_TapPoint(SonetteInput* input, int32_t x, int32_t y)
    * comment:     点击单个设备像素点
    * input:       input指针对象, x/y设备像素坐标
    * output:      SONETTE_OK / SONETTE_ERR_IO
    ***********************************************************/
    int32_t s32sHAL_Click_TapPoint(
        SonetteInput* input,
        int32_t x, int32_t y)
    {
        sonette::internal::vsHAL_Internal_SettlePoint(input, &x, &y);
        return s32sHAL_Internal_Send(input, "input tap " + std::to_string(x) + " " + std::to_string(y));
    }
    /***********************************************************
    * Function:    s32sHAL_Click_TapBox(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    * comment:     点击一个框: 取框内中心60%范围的随机点
    * input:       input指针对象, 框的四边(设备像素)
    * output:      SONETTE_OK / SONETTE_ERR_IO
    ***********************************************************/
    int32_t s32sHAL_Click_TapBox(
        SonetteInput* input,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    {
        int32_t x = 0;
        int32_t y = 0;
        sonette::internal::vsHAL_Internal_PickInBox(input, x1, y1, x2, y2, &x, &y);
        sonette::internal::vsHAL_Internal_SettlePoint(input, &x, &y);
        return s32sHAL_Internal_Send(input, "input tap " + std::to_string(x) + " " + std::to_string(y));
    }
    /***********************************************************
    * Function:    s32sHAL_Click_LongPress(SonetteInput* input, int32_t x, int32_t y, int32_t duration_ms)
    * comment:     长按
    * input:       input指针对象, x/y设备像素坐标, duration_ms时长
    * output:      SONETTE_OK / SONETTE_ERR_IO
    ***********************************************************/
    int32_t s32sHAL_Click_LongPress(
        SonetteInput* input,
        int32_t x, int32_t y,
        int32_t duration_ms)
    {
        x = s32sHAL_Internal_ClampAxis(x, input->device_width);
        y = s32sHAL_Internal_ClampAxis(y, input->device_height);
        const int32_t duration = duration_ms > 0 ? duration_ms : 1;

        return s32sHAL_Internal_Send(
            input, "input swipe " + std::to_string(x) + " " + std::to_string(y) + " " + std::to_string(x) + " " +
                    std::to_string(y) + " " + std::to_string(duration), duration
            );
    }
}   /* namespace */

/********************************global interface********************************/
extern "C"
{
    /***********************************************************
    * Function:    s32gHAL_Click_TapPoint(SonetteHandle handle, int32_t x, int32_t y)
    * comment:     点击坐标
    * input:       handle句柄, x/y设备像素坐标
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_TapPoint(
        SonetteHandle handle,
        int32_t x, int32_t y)
    {
        return u8sHAL_Internal_WithReady(handle, [x, y](SonetteInput* input) { return s32sHAL_Click_TapPoint(input, x, y); });
    }

    /***********************************************************
    * Function:    s32gHAL_Click_TapBox(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    * comment:     点击框
    * input:       handle句柄, 框的四边(设备像素)
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_TapBox(
        SonetteHandle handle,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) { return s32sHAL_Click_TapBox(input, x1, y1, x2, y2); });
    }

    /***********************************************************
    * Function:    s32gHAL_Click_TapPoint_Ref(SonetteHandle handle, int32_t x, int32_t y)
    * comment:     点击参考坐标
    * input:       handle句柄, x/y参考坐标(默认 1920x1080)
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_TapPoint_Ref(
        SonetteHandle handle,
        int32_t x, int32_t y)
    {
        return u8sHAL_Internal_WithReady(handle, [x, y](SonetteInput* input) {
            /* 实际坐标 */
            int32_t device_x = 0;
            int32_t device_y = 0;
            /* 换算为实际坐标 */
            vsHAL_Internal_RefToDevice(input, x, y, &device_x, &device_y);
            /* 点击 */
            return s32sHAL_Click_TapPoint(input, device_x, device_y);
        });
    }

    /***********************************************************
    * Function:    s32gHAL_Click_TapBox_Ref(SonetteHandle handle, int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    * comment:     点击参考框
    * input:       handle句柄, 框的四边(参考坐标)
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_TapBox_Ref(
        SonetteHandle handle,
        int32_t x1, int32_t y1, int32_t x2, int32_t y2)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            /* 实际坐标 */
            int32_t dx1 = 0;
            int32_t dy1 = 0;
            int32_t dx2 = 0;
            int32_t dy2 = 0;
            /* 换算为实际坐标 */
            vsHAL_Internal_RefToDevice(input, x1, y1, &dx1, &dy1);
            vsHAL_Internal_RefToDevice(input, x2, y2, &dx2, &dy2);
            /* 点击 */
            return s32sHAL_Click_TapBox(input, dx1, dy1, dx2, dy2);
        });
    }

    /***********************************************************
    * Function:    s32gHAL_Click_LongPress(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms)
    * comment:     长按坐标
    * input:       handle句柄, x/y坐标, duration_ms时长
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_LongPress(
        SonetteHandle handle,
        int32_t x, int32_t y,
        int32_t duration_ms)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) { return s32sHAL_Click_LongPress(input, x, y, duration_ms); });
    }

    /***********************************************************
    * Function:    s32gHAL_Click_LongPress_Ref(SonetteHandle handle, int32_t x, int32_t y, int32_t duration_ms)
    * comment:     长按参考坐标
    * input:       handle句柄, x/y参考坐标, duration_ms时长
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Click_LongPress_Ref(
        SonetteHandle handle,
        int32_t x, int32_t y,
        int32_t duration_ms)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            /* 实际坐标 */
            int32_t device_x = 0;
            int32_t device_y = 0;
            /* 换算为实际坐标 */
            vsHAL_Internal_RefToDevice(input, x, y, &device_x, &device_y);
            /* 点击 */
            return s32sHAL_Click_LongPress(input, device_x, device_y, duration_ms);
        });
    }
}   /* extern C */
