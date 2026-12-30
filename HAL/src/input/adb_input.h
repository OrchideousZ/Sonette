/*********************************************************************************
 * File     : adb_input.h
 * Brief    : 输入动作提交接口
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous
 * Date     : 26/12/30
*********************************************************************************/
#ifndef __SONETTE_HAL_INPUT_ADB_INPUT_H__
#define __SONETTE_HAL_INPUT_ADB_INPUT_H__

/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <string>
/* User */
#include "sonette/device.h"

/************************************functions***********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function:    s32sHAL_Input_Send(SonetteInput* input, const std::string& command, int32_t duration_ms)
    * comment:     节流 → 发送前检查连接 → 等待设备回执
    * input:       input-已加锁的控制器，command-输入指令，duration_ms-预计动作时长毫秒数
    * output:      SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Input_Send(SonetteInput* input, const std::string& command, int32_t duration_ms = 0);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_INPUT_ADB_INPUT_H__ */
/* end of file "adb_input.h" */