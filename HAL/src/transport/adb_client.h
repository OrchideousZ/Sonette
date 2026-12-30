/*********************************************************************************
 * File     : adb_client.h
 * Brief    : ADB 目标与单次命令接口
 * Language : CPP
 * Model    : Sonette
 * Version  : Ver0.00
 * Author   : Orchideous(feat.DeepSeek V4.1-Flash-1017)
 * Date     : 26/12/30
*********************************************************************************/
#ifndef __SONETTE_HAL_TRANSPORT_ADB_CLIENT_H__
#define __SONETTE_HAL_TRANSPORT_ADB_CLIENT_H__

/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <string>
/* User */
/* null */

/************************************functions***********************************/
namespace sonette::internal
{
    struct AdbTarget
    {
        std::wstring exe;    /* 程序路径，支持中文 */
        std::string serial;  /* 设备选定前为空，选定后所有通道共用 */
    };

    inline constexpr uint32_t u32sHAL_Adb_QueryTimeoutMs = 5000;

    /***********************************************************
    * Function  : strsHAL_Adb_StripCr(std::string line)
    * comment   : 去掉行尾的 \r \n 与空格(adb输出在Windows上带 \r\n)
    * input     : line-单行文本
    * output    : 去掉行尾字符后的文本
    ***********************************************************/
    std::string strsHAL_Adb_StripCr(std::string line);

    /***********************************************************
    * Function  : bsHAL_Adb_ResolveAdb(const std::string& explicit_path, std::wstring* out, std::string* error)
    * comment   : 定位adb: 显式路径 → %ADB_PATH% → PATH → 常见模拟器/SDK 目录
    * input     : explicit_path-指定路径，可为空，out-路径输出指针，error-错误信息输出指针
    * output    : 找到可用程序时返回 true
    ***********************************************************/
    bool bsHAL_Adb_ResolveAdb(
        const std::string& explicit_path,
        std::wstring* out, std::string* error);

    /***********************************************************
    * Function  : strsHAL_Adb_BuildAdbCommand(const std::wstring& adb_exe, const std::string& serial,
    *                                const std::wstring& args)
    * comment   : 拼一条adb命令行
    * input     : adb_exe-程序路径，serial-设备序列号，可为空，args-子命令与参数
    * output    : 可直接交给 CreateProcessW 的命令行
    ***********************************************************/
    std::wstring strsHAL_Adb_BuildAdbCommand(
        const std::wstring& adb_exe, const std::string& serial, const std::wstring& args);

    /***********************************************************
    * Function  : s32sHAL_Adb_Run(const AdbTarget& adb, const std::wstring& args, uint32_t timeout_ms,
    *                          std::string& output, std::string& error, bool binary)
    * comment   : 按目标设备执行一次ADB命令
    * input     : adb-程序与目标设备，args-命令参数，timeout_ms-超时毫秒数，output-命令输出，error-错误描述，binary-是否仅收集标准输出
    * output    : 进程退出码，负值表示执行失败
    ***********************************************************/
    int32_t s32sHAL_Adb_Run(const AdbTarget& adb, const std::wstring& args, uint32_t timeout_ms,
                           std::string& output, std::string& error, bool binary = false);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_TRANSPORT_ADB_CLIENT_H__ */
/* end of file "adb_client.h" */