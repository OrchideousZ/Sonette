/*********************************************************************************
 * File     : application.h
 * Brief    : 应用进程与前台状态
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous
 * Date     : 26/12/29
*********************************************************************************/
#ifndef __SONETTE_HAL_DEVICE_APPLICATION_H__
#define __SONETTE_HAL_DEVICE_APPLICATION_H__

/*************************************include************************************/
/* Standard */
#include <cstdint>
/* User */
#include "sonette/device.h"

/************************************functions***********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : s32sHAL_Device_IsAppForeground(SonetteInput* input, const char* package)
    * comment   : 解析dumpsys window的mCurrentFocus, 判断目标包名是否在前台
    * input     : input-已加锁的控制器，package-应用包名指针
    * output    : 1 在前台 / 0 不在前台 / 负数为错误码
    ***********************************************************/
    int32_t s32sHAL_Device_IsAppForeground(SonetteInput* input, const char* package);

    /***********************************************************
    * Function  : s32sHAL_Device_IsAppRunning(SonetteInput* input, const char* package)
    * comment   : 用pidof判断进程是否在跑
    * input     : input-已加锁的控制器，package-应用包名指针
    * output    : 1在运行 / 0没运行 / 负数为错误码
    * note      : pidof找不到进程时退出码是1, 这属于"没运行"而不是错误;
    ***********************************************************/
    int32_t s32sHAL_Device_IsAppRunning(SonetteInput* input, const char* package);

    /***********************************************************
    * Function  : s32sHAL_Device_LaunchApp(SonetteInput* input, const char* package)
    * comment   : 拉起应用
    * input     : input-已加锁的控制器，package-应用包名指针
    * output    : SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Device_LaunchApp(SonetteInput* input, const char* package);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_DEVICE_APPLICATION_H__ */
/* end of file "application.h" */