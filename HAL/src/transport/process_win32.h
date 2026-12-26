/*********************************************************************************
 * File:    process_win32.h
 * Brief:   Win32 短时进程接口
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
#ifndef SONETTE_SRC_TRANSPORT_PROCESS_WIN32_H
#define SONETTE_SRC_TRANSPORT_PROCESS_WIN32_H

/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <string>

namespace sonette::internal
{
    /***********************************************************
    * Function:    s32sHAL_Process_Run(const std::wstring& command_line, uint32_t timeout_ms,
    *                                std::string& out, std::string& error, bool binary)
    * comment:     启动隐藏进程，限时收集文本或二进制输出
    * input:       command_line-完整命令行，timeout_ms-超时毫秒数，out-输出字节串，error-错误描述，binary-是否仅收集标准输出
    * output:      进程退出码，负值表示启动失败或超时
    ***********************************************************/
    int32_t s32sHAL_Process_Run(
        const std::wstring& command_line,
        uint32_t timeout_ms,
        std::string& out, std::string& error, bool binary);
}   /* namespace sonette::internal */

#endif /* SONETTE_SRC_TRANSPORT_PROCESS_WIN32_H */
