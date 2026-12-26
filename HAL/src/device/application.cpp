/*********************************************************************************
 * File:    application.cpp
 * Brief:   查询前台与运行状态、启动应用
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <string>
/* User */
#include "common/text.h"
#include "device/application.h"
#include "device/controller.h"
#include "transport/adb_client.h"

/********************************static functions********************************/
namespace
{
    constexpr uint32_t u32sHAL_App_TimeoutMs = 15000;
    constexpr uint32_t u32sHAL_App_ForegroundTimeoutMs = 10000;
}   /* namespace */

/********************************global interface********************************/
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
    int32_t s32sHAL_Device_IsAppForeground(SonetteInput* input, const char* package)
    {
        if (package == nullptr || *package == '\0')
        {
            return SONETTE_ERR_INVALID_ARG;
        }

        std::string output;
        std::string error;
        const int32_t exit_code = s32sHAL_Adb_Run(
            input->adb, L"shell dumpsys window", u32sHAL_App_ForegroundTimeoutMs, output, error);

        if (exit_code < 0)
        {
            return input->s32sHAL_Device_SetError(exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "dumpsys window 执行失败: " + error);
        }

        const size_t focus_pos = output.find("mCurrentFocus");
        if (focus_pos == std::string::npos)
        {
            return 0;
        }
        size_t line_end = output.find('\n', focus_pos);
        if (line_end == std::string::npos)
        {
            line_end = output.size();
        }
        const std::string focus_line = output.substr(focus_pos, line_end - focus_pos);
        input->vsHAL_Device_SetOk();
        return focus_line.find(package) != std::string::npos ? 1 : 0;
    }   /* end of function "s32sHAL_Device_IsAppForeground" */

    /***********************************************************
    * Function:    s32sHAL_Device_IsAppRunning(SonetteInput* input, const char* package)
    * comment:     用 pidof 判断进程是否在跑
    * input:       input-已加锁的控制器，package-应用包名指针
    * output:      1 在运行 / 0 没运行 / 负数为错误码
    * note:        pidof 找不到进程时退出码是 1, 这属于"没运行"而不是错误;
    *              刻意不用 `dumpsys | grep` —— 经 adb 两层引号传递后管道会被远端 shell 误解析
    ***********************************************************/
    int32_t s32sHAL_Device_IsAppRunning(SonetteInput* input, const char* package)
    {
        if (package == nullptr || *package == '\0')
        {
            return SONETTE_ERR_INVALID_ARG;
        }

        const std::wstring args = L"shell pidof " + strsHAL_Text_Utf8ToWide(package);
        std::string output;
        std::string error;
        const int32_t exit_code = s32sHAL_Adb_Run(
            input->adb, args, u32sHAL_Adb_QueryTimeoutMs, output, error);

        if (exit_code < 0)
        {
            return input->s32sHAL_Device_SetError(exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "pidof 执行失败: " + error);
        }
        if (exit_code != 0)
        {
            /* pidof 用非 0 退出码表示"没有这个进程" */
            input->vsHAL_Device_SetOk();
            return 0;
        }
        return output.find_first_not_of(" \t\r\n") != std::string::npos ? 1 : 0;
    }   /* end of function "s32sHAL_Device_IsAppRunning" */

    /***********************************************************
    * Function:    s32sHAL_Device_LaunchApp(SonetteInput* input, const char* package)
    * comment:     monkey -p <pkg> -c android.intent.category.LAUNCHER 1 拉起应用
    * input:       input-已加锁的控制器，package-应用包名指针
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Device_LaunchApp(SonetteInput* input, const char* package)
    {
        if (package == nullptr || *package == '\0')
        {
            return SONETTE_ERR_INVALID_ARG;
        }

        const std::wstring args = L"shell monkey -p " + strsHAL_Text_Utf8ToWide(package) +
                                  L" -c android.intent.category.LAUNCHER 1";
        std::string output;
        std::string error;
        const int32_t exit_code = s32sHAL_Adb_Run(
            input->adb, args, u32sHAL_App_TimeoutMs, output, error);

        if (exit_code < 0)
        {
            return input->s32sHAL_Device_SetError(exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "拉起应用失败: " + error);
        }
        if (exit_code != 0)
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, "monkey 返回 " + std::to_string(exit_code) + ": " + output);
        }

        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Device_LaunchApp" */
}   /* namespace sonette::internal */
