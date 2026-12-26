/*********************************************************************************
 * File:    adb_input.cpp
 * Brief:   按句柄节流并提交输入命令
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <thread>
/* User */
#include "input/adb_input.h"
#include "device/controller.h"

/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function:    s32sHAL_Input_Send(SonetteInput* input, const std::string& command, int32_t duration_ms)
    * comment:     节流 → 发送前检查连接 → 等待设备回执
    * input:       input-已加锁的控制器，command-输入指令，duration_ms-预计动作时长毫秒数
    * output:      SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Input_Send(SonetteInput* input, const std::string& command, int32_t duration_ms)
    {
        /* 节流: 两次动作之间的最小间隔 */
        if (input->min_interval_ms > 0 && input->has_last_action)
        {
            const auto target = input->last_action + std::chrono::milliseconds(input->min_interval_ms);
            const auto now = std::chrono::steady_clock::now();
            if (now < target)
            {
                std::this_thread::sleep_for(target - now);
            }
        }

        std::string reason;
        const int32_t status = s32sHAL_Shell_Send(*input->shell, input->adb, command, duration_ms, reason);
        if (status != SONETTE_OK)
        {
            return input->s32sHAL_Device_SetError(status, reason);
        }
        input->last_action = std::chrono::steady_clock::now();
        input->has_last_action = true;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Input_Send" */
}   /* namespace sonette::internal */
