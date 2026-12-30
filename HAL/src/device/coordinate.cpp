/*********************************************************************************
 * File     : coordinate.cpp
 * Brief    : 坐标缩放、框内采样与抖动边界
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous(feat.GPT-6.3-Astra, Qwen3-2507)
 * Date     : 26/12/30
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <algorithm>
#include <cmath>
#include <cstdint>
/* User */
#include "device/coordinate.h"
#include "device/controller.h"

/********************************static functions********************************/
namespace
{
    /* 框内采样的边距比例，0.2表示每侧缩进20% */
    constexpr double dsHAL_Coordinate_BoxMargin = 0.2;

    /***********************************************************
    * Function  : s32sHAL_Coordinate_ScaleAxis(int32_t value, int32_t from, int32_t to)
    * comment   : 单轴坐标换算
    * input     : value-原始坐标，from-源尺寸，to-目标尺寸
    * output    : 换算后的坐标
    ***********************************************************/
    int32_t s32sHAL_Coordinate_ScaleAxis(int32_t value, int32_t from, int32_t to)
    {
        /* 源尺寸或目标尺寸≤0 时，直接原值返回 */
        if (from <= 0 || to <= 0)
        {
            return value;
        }
        return static_cast<int32_t>(std::llround(
            static_cast<double>(value) * static_cast<double>(to) / static_cast<double>(from)));
    }   /* end of function "s32sHAL_Coordinate_ScaleAxis" */

    /***********************************************************
    * Function  : vsHAL_Coordinate_JitterPoint(SonetteInput* input, int32_t* x, int32_t* y)
    * comment   : 叠加 ±jitter 抖动(关闭拟人化时不动)
    * input     : input-控制器，x-横坐标读写指针，y-纵坐标读写指针
    * output    : null
    ***********************************************************/
    void vsHAL_Coordinate_JitterPoint(SonetteInput* input, int32_t* x, int32_t* y)
    {
        if (!input->humanize || input->jitter <= 0)
        {
            return;
        }
        std::uniform_int_distribution<int32_t> distribution(-input->jitter, input->jitter);
        *x += distribution(input->rng);
        *y += distribution(input->rng);
    }   /* end of function "vsHAL_Coordinate_JitterPoint" */
}   /* namespace */

/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : s32sHAL_Coordinate_ClampAxis(int32_t value, int32_t limit)
    * comment   : 坐标收敛到 [0, limit-1]
    * input     : value-原始坐标，limit-单轴尺寸
    * output    : 收敛后的坐标
    ***********************************************************/
    int32_t s32sHAL_Coordinate_ClampAxis(int32_t value, int32_t limit)
    {
        if (limit <= 0)
        {
            return value;
        }
        if (value < 0)
        {
            return 0;
        }
        /* 防止抖动让点击坐标跑到屏幕外 */
        return value >= limit ? limit - 1 : value;
    }   /* end of function "s32sHAL_Coordinate_ClampAxis" */

    /***********************************************************
    * Function  : vsHAL_Coordinate_RefToDevice(const SonetteInput* input, int32_t ref_x, int32_t ref_y,
    *                            int32_t* device_x, int32_t* device_y)
    * comment   : 参考坐标 → 设备像素(双轴)
    * input     : input-控制器，ref_x-参考横坐标，ref_y-参考纵坐标，device_x-横坐标输出指针，device_y-纵坐标输出指针
    * output    : null
    ***********************************************************/
    void vsHAL_Coordinate_RefToDevice(const SonetteInput* input, int32_t ref_x, int32_t ref_y, int32_t* device_x, int32_t* device_y)
    {
        /* 分别按控制器的宽高比例写回像素坐标。 */
        *device_x = s32sHAL_Coordinate_ScaleAxis(ref_x, input->reference_width, input->device_width);
        *device_y = s32sHAL_Coordinate_ScaleAxis(ref_y, input->reference_height, input->device_height);
    }   /* end of function "vsHAL_Coordinate_RefToDevice" */

    /***********************************************************
    * Function  : vsHAL_Coordinate_PickInBox(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    *                          int32_t* out_x, int32_t* out_y)
    * comment   : 在框内取中心60%的随机点(与 Sonette random_point_in_box 一致)
    * input     : input-控制器，x1-左边界，y1-上边界，x2-右边界，y2-下边界，out_x-横坐标输出指针，out_y-纵坐标输出指针
    * output    : null
    ***********************************************************/
    void vsHAL_Coordinate_PickInBox(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t* out_x, int32_t* out_y)
    {
        if (x2 < x1)
        {
            std::swap(x1, x2);
        }
        if (y2 < y1)
        {
            std::swap(y1, y2);
        }

        /* 计算x方向和y方向的边距 */
        const double margin_x = (x2 - x1) * dsHAL_Coordinate_BoxMargin;
        const double margin_y = (y2 - y1) * dsHAL_Coordinate_BoxMargin;

        double low_x = x1 + margin_x;
        double high_x = x2 - margin_x;
        double low_y = y1 + margin_y;
        double high_y = y2 - margin_y;

        /* 框太小时退化为中心点 */
        if (high_x < low_x)
        {
            low_x = high_x = (x1 + x2) * 0.5;
        }
        if (high_y < low_y)
        {
            low_y = high_y = (y1 + y2) * 0.5;
        }

        std::uniform_real_distribution<double> distribution_x(low_x, high_x);
        std::uniform_real_distribution<double> distribution_y(low_y, high_y);
        /* 用当前句柄的随机数引擎采样，写回框内像素点。 */
        *out_x = static_cast<int32_t>(std::lround(distribution_x(input->rng)));
        *out_y = static_cast<int32_t>(std::lround(distribution_y(input->rng)));
    }   /* end of function "vsHAL_Coordinate_PickInBox" */

    /***********************************************************
    * Function  : vsHAL_Coordinate_SettlePoint(SonetteInput* input, int32_t* x, int32_t* y)
    * comment   : 抖动+收敛到屏幕内
    * input     : input-控制器，x-横坐标读写指针，y-纵坐标读写指针
    * output    : 无
    ***********************************************************/
    void vsHAL_Coordinate_SettlePoint(SonetteInput* input, int32_t* x, int32_t* y)
    {
        vsHAL_Coordinate_JitterPoint(input, x, y);
        *x = s32sHAL_Coordinate_ClampAxis(*x, input->device_width);
        *y = s32sHAL_Coordinate_ClampAxis(*y, input->device_height);
    }   /* end of function "vsHAL_Coordinate_SettlePoint" */
}   /* namespace sonette::internal */
/* end of file "coordinate.cpp" */