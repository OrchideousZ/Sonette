/*********************************************************************************
 * File:    application.h
 * Brief:   应用进程与前台状态
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
#ifndef SONETTE_SRC_DEVICE_APPLICATION_H
#define SONETTE_SRC_DEVICE_APPLICATION_H

/*************************************include************************************/
/* Standard */
#include <cstdint>
/* User */
#include "sonette/device.h"

namespace sonette::internal
{
    /***********************************************************
    * Function:    s32sHAL_Device_IsAppForeground(SonetteInput* input, const char* package)
    * comment:     解析 dumpsys window 的 mCurrentFocus, 判断目标包名是否在前台
    * input:       input-已加锁的控制器，package-应用包名指针
    * output:      1 在前台 / 0 不在前台 / 负数为错误码
    * note:        不用 `dumpsys | grep` —— 管道经 adb 两层引号传递会被远端 shell 误解析;
    *              直接取整段 dumpsys 在本地按行找, 只跑一次(登录前判定), 开销可接受
    ***********************************************************/
    int32_t s32sHAL_Device_IsAppForeground(SonetteInput* input, const char* package);

    /***********************************************************
    * Function:    s32sHAL_Device_IsAppRunning(SonetteInput* input, const char* package)
    * comment:     用 pidof 判断进程是否在跑
    * input:       input-已加锁的控制器，package-应用包名指针
    * output:      1 在运行 / 0 没运行 / 负数为错误码
    * note:        pidof 找不到进程时退出码是 1, 这属于"没运行"而不是错误;
    *              刻意不用 `dumpsys | grep` —— 经 adb 两层引号传递后管道会被远端 shell 误解析
    ***********************************************************/
    int32_t s32sHAL_Device_IsAppRunning(SonetteInput* input, const char* package);

    /***********************************************************
    * Function:    s32sHAL_Device_LaunchApp(SonetteInput* input, const char* package)
    * comment:     monkey -p <pkg> -c android.intent.category.LAUNCHER 1 拉起应用
    * input:       input-已加锁的控制器，package-应用包名指针
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Device_LaunchApp(SonetteInput* input, const char* package);
}   /* namespace sonette::internal */

#endif /* SONETTE_SRC_DEVICE_APPLICATION_H */
