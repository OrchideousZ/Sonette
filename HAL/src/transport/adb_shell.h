/*********************************************************************************
 * File     : adb_shell.h
 * Brief    : 常驻 ADB 会话及其独占所有权
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
*********************************************************************************/
#ifndef SONETTE_SRC_TRANSPORT_ADB_SHELL_H
#define SONETTE_SRC_TRANSPORT_ADB_SHELL_H

/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <memory>
/* User */
#include "transport/adb_client.h"

namespace sonette::internal
{
    struct AdbShell;

    /***********************************************************
    * Function:    vsHAL_Shell_Destroy(AdbShell* shell)
    * comment:     释放常驻进程和管道
    * input:       shell-本句柄独占的会话指针
    * output:      无
    ***********************************************************/
    void vsHAL_Shell_Destroy(AdbShell* shell);

    using ShellPtr = std::unique_ptr<AdbShell, decltype(&vsHAL_Shell_Destroy)>;

    /***********************************************************
    * Function:    s32sHAL_Shell_Open(ShellPtr& shell, const AdbTarget& adb, std::string& error)
    * comment:     创建会话并连接指定设备
    * input:       shell-写回独占会话，adb-目标设备，error-错误描述
    * output:      成功返回 SONETTE_OK，分配失败或连接失败返回负值
    ***********************************************************/
    int32_t s32sHAL_Shell_Open(ShellPtr& shell, const AdbTarget& adb, std::string& error);

    /***********************************************************
    * Function:    s32sHAL_Shell_Send(AdbShell& shell, const AdbTarget& adb, const std::string& command,
    *                          int32_t duration_ms, std::string& reason)
    * comment:     发送前检查连接，写入一次并等待匹配的回执
    * input:       shell-独占会话，adb-目标设备，command-输入命令，duration_ms-动作时长毫秒数，reason-失败原因
    * output:      SONETTE_OK、SONETTE_ERR_IO 或 SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Shell_Send(AdbShell& shell, const AdbTarget& adb, const std::string& command,
                              int32_t duration_ms, std::string& reason);
}   /* namespace sonette::internal */

#endif /* SONETTE_SRC_TRANSPORT_ADB_SHELL_H */
