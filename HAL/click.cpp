/*********************************************************************************
 * File:    click.cpp
 * Brief:   点击与长按动作
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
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
    using sonette::internal::u8sHAL_Internal_WithReady;
    /***********************************************************
    * Function:    u8sHAL_Click_TapPoint(SonetteInput* input, int x, int y)
    * comment:     点击单个设备像素点
    * input:       input指针对象, x/y设备像素坐标
    * output:      SONETTE_OK / SONETTE_ERR_IO
    ***********************************************************/
    int u8sHAL_Click_TapPoint(
        SonetteInput* input,
        int x, int y)
    {
        sonette::internal::vsHAL_Internal_SettlePoint(input, &x, &y);
        return u8sHAL_Internal_Send(input, "input tap " + std::to_string(x) + " " + std::to_string(y));
    }
    /***********************************************************
    * Function:    u8sHAL_Click_TapBox(SonetteInput* input, int x1, int y1, int x2, int y2)
    * comment:     点击一个框: 取框内中心60%范围的随机点
    * input:       input指针对象, 框的四边(设备像素)
    * output:      SONETTE_OK / SONETTE_ERR_IO
    ***********************************************************/
    int u8sHAL_Click_TapBox(
        SonetteInput* input,
        int x1, int y1, int x2, int y2)
    {
        int x = 0;
        int y = 0;
        sonette::internal::vsHAL_Internal_PickInBox(input, x1, y1, x2, y2, &x, &y);
        sonette::internal::vsHAL_Internal_SettlePoint(input, &x, &y);
        return u8sHAL_Internal_Send(input, "input tap " + std::to_string(x) + " " + std::to_string(y));
    }
    /***********************************************************
    * Function:    u8sHAL_Click_LongPress(SonetteInput* input, int x, int y, int duration_ms)
    * comment:     长按
    * input:       input指针对象, x/y设备像素坐标, duration_ms时长
    * output:      SONETTE_OK / SONETTE_ERR_IO
    ***********************************************************/
    int u8sHAL_Click_LongPress(
        SonetteInput* input,
        int x, int y,
        int duration_ms)
    {
        x = u8sHAL_Internal_ClampAxis(x, input->device_width);
        y = u8sHAL_Internal_ClampAxis(y, input->device_height);
        const int duration = duration_ms > 0 ? duration_ms : 1;

        return u8sHAL_Internal_Send(
            input, "input swipe " + std::to_string(x) + " " + std::to_string(y) + " " + std::to_string(x) + " " +
                    std::to_string(y) + " " + std::to_string(duration), duration
            );
    }
}   /* namespace */

/********************************************************************************/
/********************************public interface********************************/
/********************************************************************************/
extern "C"
{
    /***********************************************************
    * Function:    u8gHAL_Click_TapPoint(SonetteHandle handle, int x, int y)
    * comment:     点击坐标
    * input:       handle句柄, x/y设备像素坐标
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int u8gHAL_Click_TapPoint(
        SonetteHandle handle,
        int x, int y)
    {
        return u8sHAL_Internal_WithReady(handle, [x, y](SonetteInput* input) { return u8sHAL_Click_TapPoint(input, x, y); });
    }

    /***********************************************************
    * Function:    u8gHAL_Click_TapBox(SonetteHandle handle, int x1, int y1, int x2, int y2)
    * comment:     点击框
    * input:       handle句柄, 框的四边(设备像素)
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int u8gHAL_Click_TapBox(
        SonetteHandle handle,
        int x1, int y1, int x2, int y2)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) { return u8sHAL_Click_TapBox(input, x1, y1, x2, y2); });
    }

    /***********************************************************
    * Function:    u8gHAL_Click_TapPoint_Ref(SonetteHandle handle, int x, int y)
    * comment:     点击参考坐标
    * input:       handle句柄, x/y参考坐标(默认 1920x1080)
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int u8gHAL_Click_TapPoint_Ref(
        SonetteHandle handle,
        int x, int y)
    {
        return u8sHAL_Internal_WithReady(handle, [x, y](SonetteInput* input) {
            /* 实际坐标 */
            int device_x = 0;
            int device_y = 0;
            /* 换算为实际坐标 */
            vsHAL_Internal_RefToDevice(input, x, y, &device_x, &device_y);
            /* 点击 */
            return u8sHAL_Click_TapPoint(input, device_x, device_y);
        });
    }

    /***********************************************************
    * Function:    u8gHAL_Click_TapBox_Ref(SonetteHandle handle, int x1, int y1, int x2, int y2)
    * comment:     点击参考框
    * input:       handle句柄, 框的四边(参考坐标)
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int u8gHAL_Click_TapBox_Ref(
        SonetteHandle handle,
        int x1, int y1, int x2, int y2)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            /* 实际坐标 */
            int dx1 = 0;
            int dy1 = 0;
            int dx2 = 0;
            int dy2 = 0;
            /* 换算为实际坐标 */
            vsHAL_Internal_RefToDevice(input, x1, y1, &dx1, &dy1);
            vsHAL_Internal_RefToDevice(input, x2, y2, &dx2, &dy2);
            /* 点击 */
            return u8sHAL_Click_TapBox(input, dx1, dy1, dx2, dy2);
        });
    }

    /***********************************************************
    * Function:    u8gHAL_Click_LongPress(SonetteHandle handle, int x, int y, int duration_ms)
    * comment:     长按坐标
    * input:       handle句柄, x/y坐标, duration_ms时长
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int u8gHAL_Click_LongPress(
        SonetteHandle handle,
        int x, int y,
        int duration_ms)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) { return u8sHAL_Click_LongPress(input, x, y, duration_ms); });
    }

    /***********************************************************
    * Function:    u8gHAL_Click_LongPress_Ref(SonetteHandle handle, int x, int y, int duration_ms)
    * comment:     长按参考坐标
    * input:       handle句柄, x/y参考坐标, duration_ms时长
    * output:      SONETTE_OK / SONETTE_ERR_STATE / SONETTE_ERR_IO
    ***********************************************************/
    SONETTE_API int u8gHAL_Click_LongPress_Ref(
        SonetteHandle handle,
        int x, int y,
        int duration_ms)
    {
        return u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            /* 实际坐标 */
            int device_x = 0;
            int device_y = 0;
            /* 换算为实际坐标 */
            vsHAL_Internal_RefToDevice(input, x, y, &device_x, &device_y);
            /* 点击 */
            return u8sHAL_Click_LongPress(input, device_x, device_y, duration_ms);
        });
    }
}   /* extern C */
