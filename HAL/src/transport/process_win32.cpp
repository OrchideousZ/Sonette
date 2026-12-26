/*********************************************************************************
 * File:    process_win32.cpp
 * Brief:   Win32 短时进程与输出管道
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <algorithm>
#include <cstdint>
#include <windows.h>
/* User */
#include "sonette/types.h"
#include "transport/process_win32.h"

/********************************global interface********************************/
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
        std::string& out, std::string& error, bool binary)
    {
        SECURITY_ATTRIBUTES attr{};
        attr.nLength = sizeof(attr);
        attr.bInheritHandle = TRUE;

        HANDLE read_pipe = nullptr;
        HANDLE write_pipe = nullptr;
        if (!::CreatePipe(&read_pipe, &write_pipe, &attr, 0))
        {
            error = "CreatePipe 失败";
            return SONETTE_ERR_SPAWN;
        }
        ::SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0);

        HANDLE nul = ::CreateFileW(
            L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &attr, OPEN_EXISTING,
            0, nullptr);
        if (nul == INVALID_HANDLE_VALUE)
        {
            ::CloseHandle(read_pipe);
            ::CloseHandle(write_pipe);
            error = "打开 NUL 设备失败";
            return SONETTE_ERR_SPAWN;
        }

        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        startup.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        startup.wShowWindow = SW_HIDE;
        startup.hStdInput = nul;
        startup.hStdOutput = write_pipe;
        /* 文本查询保留诊断，二进制截图仅收集标准输出。 */
        startup.hStdError = binary ? nul : write_pipe;

        PROCESS_INFORMATION proc{};
        std::wstring mutable_cmd = command_line; /* CreateProcessW 需要可写缓冲区 */
        const BOOL created = ::CreateProcessW(
            nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr,
            &startup, &proc);

        const DWORD create_error = created ? 0 : ::GetLastError();
        ::CloseHandle(write_pipe);
        ::CloseHandle(nul);

        if (!created)
        {
            ::CloseHandle(read_pipe);
            error = "CreateProcess 失败(error=" + std::to_string(create_error) + ")";
            return SONETTE_ERR_SPAWN;
        }

        const ULONGLONG deadline = ::GetTickCount64() + timeout_ms;
        char buffer[4096];
        bool timed_out = false;

        for (;;)
        {
            DWORD available = 0;
            if (::PeekNamedPipe(read_pipe, nullptr, 0, nullptr, &available, nullptr) && available > 0)
            {
                DWORD got = 0;
                const DWORD want = (std::min)(available, static_cast<DWORD>(sizeof(buffer)));
                if (::ReadFile(read_pipe, buffer, want, &got, nullptr) && got > 0)
                {
                    out.append(buffer, got);
                    continue;
                }
            }

            if (::WaitForSingleObject(proc.hProcess, 10) == WAIT_OBJECT_0)
            {
                /* 进程已退出: 把管道里剩余数据读干净 */
                for (;;)
                {
                    DWORD left = 0;
                    if (!::PeekNamedPipe(read_pipe, nullptr, 0, nullptr, &left, nullptr) || left == 0)
                    {
                        break;
                    }
                    DWORD got = 0;
                    const DWORD want = (std::min)(left, static_cast<DWORD>(sizeof(buffer)));
                    if (!::ReadFile(read_pipe, buffer, want, &got, nullptr) || got == 0)
                    {
                        break;
                    }
                    out.append(buffer, got);
                }
                break;
            }

            if (::GetTickCount64() > deadline)
            {
                ::TerminateProcess(proc.hProcess, 1);
                timed_out = true;
                break;
            }
        }

        ::CloseHandle(read_pipe);

        DWORD exit_code = 0;
        ::GetExitCodeProcess(proc.hProcess, &exit_code);
        ::CloseHandle(proc.hThread);
        ::CloseHandle(proc.hProcess);

        if (timed_out)
        {
            error = "adb 命令超时";
            return SONETTE_ERR_TIMEOUT;
        }
        return static_cast<int32_t>(exit_code);
    }   /* end of function "s32sHAL_Process_Run" */
}   /* namespace sonette::internal */
