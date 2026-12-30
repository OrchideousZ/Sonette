/*********************************************************************************
 * File     : adb_input.cpp
 * Brief    : 按句柄节流并提交输入命令
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous(feat.GPT-6.3-Astra, Qwen3-2507)
 * Date     : 26/12/30
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <thread>
/* User */
#include "input/adb_input.h"
#include "device/controller.h"

/********************************static functions********************************/
/* null */


/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : s32sHAL_Input_Send(SonetteInput* input, const std::string& command, int32_t duration_ms)
    * comment   : 节流 → 发送前检查连接 → 等待设备回执
    * input     : input-已加锁的控制器，command-输入指令，duration_ms-预计动作时长毫秒数
    * output    : SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Input_Send(SonetteInput* input, const std::string& command, int32_t duration_ms)
    {
        /* 用户配置了最小间隔，且之前已经发过至少一条命令 */
        if (input->min_interval_ms > 0 && input->has_last_action)
        {
            /* 计算最早可以发送的时间点 = 上次动作时间+最小间隔 */
            const auto target = input->last_action + std::chrono::milliseconds(input->min_interval_ms);
            /* 取当前时间 */
            const auto now = std::chrono::steady_clock::now();
            if (now < target)
            {
                /* 如果当前时间还没到target，sleep到target */
                std::this_thread::sleep_for(target - now);
            }
        }

        /* 发送命令 */
        std::string reason;
        /* 把command写入shell的stdin，然后等待设备回执 */
        const int32_t status = s32sHAL_Shell_Send(*input->shell, input->adb, command, duration_ms, reason);
        if (status != SONETTE_OK)
        {
            /* 发送失败，把错误码和原因写回控制器，同时返回错误码 */
            return input->s32sHAL_Device_SetError(status, reason);
        }
        
        /* 记录时间戳与状态 */
        /* 记录本次动作的完成时间 */
        input->last_action = std::chrono::steady_clock::now();
        /* 标记已发过命令 */
        input->has_last_action = true;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Input_Send" */
}   /* namespace sonette::internal */
/* end of file "adb_input.cpp" */