/*********************************************************************************
 * File     : coordinate.h
 * Brief    : 设备坐标换算与取点
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous(feat.GPT-6.3-Astra, Qwen3-2507)
 * Date     : 26/12/30
*********************************************************************************/
#ifndef __SONETTE_HAL_DEVICE_COORDINATE_H__
#define __SONETTE_HAL_DEVICE_COORDINATE_H__

/*************************************include************************************/
/* Standard */
#include <cstdint>
/* User */
#include "sonette/device.h"

/************************************functions***********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : s32sHAL_Coordinate_ClampAxis(int32_t value, int32_t limit)
    * comment   : 坐标收敛到 [0, limit-1]
    * input     : value-原始坐标，limit-单轴尺寸
    * output    : 收敛后的坐标
    ***********************************************************/
    int32_t s32sHAL_Coordinate_ClampAxis(int32_t value, int32_t limit);

    /***********************************************************
    * Function  : vsHAL_Coordinate_RefToDevice(const SonetteInput* input, int32_t ref_x, int32_t ref_y,
    *                            int32_t* device_x, int32_t* device_y)
    * comment   : 参考坐标 → 设备像素(双轴)
    * input     : input-控制器，ref_x-参考横坐标，ref_y-参考纵坐标，device_x-横坐标输出指针，device_y-纵坐标输出指针
    * output    : null
    ***********************************************************/
    void vsHAL_Coordinate_RefToDevice(const SonetteInput* input, int32_t ref_x, int32_t ref_y, int32_t* device_x, int32_t* device_y);

    /***********************************************************
    * Function  : vsHAL_Coordinate_PickInBox(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2,
    *                          int32_t* out_x, int32_t* out_y)
    * comment   : 在框内取中心60%的随机点
    * input     : input-控制器，x1-左边界，y1-上边界，x2-右边界，y2-下边界，out_x-横坐标输出指针，out_y-纵坐标输出指针
    * output    : null
    ***********************************************************/
    void vsHAL_Coordinate_PickInBox(SonetteInput* input, int32_t x1, int32_t y1, int32_t x2, int32_t y2, int32_t* out_x, int32_t* out_y);

    /***********************************************************
    * Function  : vsHAL_Coordinate_SettlePoint(SonetteInput* input, int32_t* x, int32_t* y)
    * comment   : 抖动 + 收敛到屏幕内, 一步完成
    * input     : input-控制器，x-横坐标读写指针，y-纵坐标读写指针
    * output    : null
    ***********************************************************/
    void vsHAL_Coordinate_SettlePoint(SonetteInput* input, int32_t* x, int32_t* y);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_DEVICE_COORDINATE_H__ */
/* end of file "coordinate.h" */