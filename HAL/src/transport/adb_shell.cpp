/*********************************************************************************
 * File:    adb_shell.cpp
 * Brief:   常驻 adb shell 进程、命令回执与重连
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <algorithm>
#include <cstdint>
#include <new>
#include <windows.h>
/* User */
#include "sonette/types.h"
#include "transport/adb_shell.h"

/********************************global interface********************************/
namespace sonette::internal
{
    struct AdbShell
    {
        HANDLE process = nullptr;    /* adb.exe 进程 */
        HANDLE stdout_pipe = nullptr;
        uint64_t sequence = 0;
        HANDLE stdin_pipe = nullptr; /* 写入 adb 的 stdin */

        /***********************************************************
        * Function:    ~AdbShell()
        * comment:     回收常驻进程与管道
        * input:       无
        * output:      无
        ***********************************************************/
        ~AdbShell()
        {
            vsHAL_Shell_Stop();
        }   /* end of function "~AdbShell" */

        /***********************************************************
        * Function:    bsHAL_Shell_Start(const AdbTarget& adb, std::string* error)
        * comment:     起一个常驻 `adb shell`, 之后每次动作只写一行
        * input:       adb-目标设备，error-错误描述输出指针
        * output:      会话就绪返回 true
        ***********************************************************/
        bool bsHAL_Shell_Start(
            const AdbTarget& adb,
            std::string* error)
        {
            vsHAL_Shell_Stop();

            SECURITY_ATTRIBUTES attr{};
            attr.nLength = sizeof(attr);
            attr.bInheritHandle = TRUE;

            HANDLE read_pipe = nullptr;
            HANDLE write_pipe = nullptr;
            if (!::CreatePipe(&read_pipe, &write_pipe, &attr, 0))
            {
                if (error)
                {
                    *error = "CreatePipe(stdin) 失败";
                }
                return false;
            }
            ::SetHandleInformation(write_pipe, HANDLE_FLAG_INHERIT, 0);

            HANDLE reader = nullptr, writer = nullptr;
            if (!::CreatePipe(&reader, &writer, &attr, 0) ||
                !::SetHandleInformation(reader, HANDLE_FLAG_INHERIT, 0))
            {
                if (reader)
                {
                    ::CloseHandle(reader);
                }
                if (writer)
                {
                    ::CloseHandle(writer);
                }
                ::CloseHandle(read_pipe);
                ::CloseHandle(write_pipe);
                if (error)
                {
                    *error = "创建 shell 回执管道失败";
                }
                return false;
            }

            STARTUPINFOW startup{};
            startup.cb = sizeof(startup);
            startup.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
            startup.wShowWindow = SW_HIDE;
            startup.hStdInput = read_pipe;
            startup.hStdOutput = writer;
            startup.hStdError = writer;

            std::wstring command_line = strsHAL_Adb_BuildAdbCommand(adb.exe, adb.serial, L"shell -T");

            PROCESS_INFORMATION proc{};
            const BOOL created = ::CreateProcessW(
                nullptr, command_line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr,
                &startup, &proc);

            const DWORD create_error = created ? 0 : ::GetLastError();
            ::CloseHandle(read_pipe);
            ::CloseHandle(writer);

            if (!created)
            {
                ::CloseHandle(reader);
                ::CloseHandle(write_pipe);
                if (error)
                {
                    *error = "CreateProcess(adb shell) 失败(error=" + std::to_string(create_error) + ")";
                }
                return false;
            }

            process = proc.hProcess;
            ::CloseHandle(proc.hThread);
            stdin_pipe = write_pipe;
            stdout_pipe = reader;

            /* shell 起来就退, 通常意味着序列号不对 / 设备掉线 */
            if (::WaitForSingleObject(process, 150) == WAIT_OBJECT_0)
            {
                vsHAL_Shell_Stop();
                if (error)
                {
                    *error = "adb shell 立即退出(设备不可用?)";
                }
                return false;
            }
            return true;
        }   /* end of function "bsHAL_Shell_Start" */

        /***********************************************************
        * Function:    bsHAL_Shell_WriteLine(const std::string& line)
        * comment:     写入一行命令(自动补 \n); 返回 false 表示连接已坏, 需要重连
        * input:       line-命令文本，不含换行
        * output:      true 写入成功
        ***********************************************************/
        bool bsHAL_Shell_WriteLine(const std::string& line)
        {
            if (stdin_pipe == nullptr || !bsHAL_Shell_IsAlive())
            {
                return false;
            }
            std::string data = line;
            data.push_back('\n');

            size_t offset = 0;
            while (offset < data.size())
            {
                DWORD written = 0;
                const DWORD want = static_cast<DWORD>(data.size() - offset);
                if (!::WriteFile(stdin_pipe, data.data() + offset, want, &written, nullptr) || written == 0)
                {
                    return false;
                }
                offset += written;
            }
            return true;
        }   /* end of function "bsHAL_Shell_WriteLine" */

        /***********************************************************
        * Function:    s32sHAL_Shell_Execute(const std::string& command, int32_t duration_ms, std::string& reason)
        * comment:     用递增序号过滤旧回执，按动作时长追加等待时间
        * input:       command-输入命令，duration_ms-动作时长毫秒数，reason-失败原因
        * output:      SONETTE_OK、SONETTE_ERR_IO 或 SONETTE_ERR_TIMEOUT
        ***********************************************************/
        int32_t s32sHAL_Shell_Execute(const std::string& command, int32_t duration_ms, std::string& reason)
        {
            const auto marker = "SONETTE_" + std::to_string(++sequence) + ":";
            const auto deadline = ::GetTickCount64() + u32sHAL_Adb_QueryTimeoutMs + duration_ms;
            if (!bsHAL_Shell_WriteLine(command + "; printf '\\n" + marker + "%d\\n' \"$?\""))
            {
                reason = "adb shell 写入失败";
                return SONETTE_ERR_IO;
            }
            std::string pending;
            while (::GetTickCount64() < deadline)
            {
                DWORD available = 0;
                if (!::PeekNamedPipe(stdout_pipe, nullptr, 0, nullptr, &available, nullptr))
                {
                    break;
                }
                if (!available)
                {
                    if (!bsHAL_Shell_IsAlive())
                    {
                        break;
                    }
                    ::Sleep(1);
                    continue;
                }
                char data[1024];
                DWORD got = 0;
                if (!::ReadFile(stdout_pipe, data, (std::min)(available, DWORD(sizeof(data))), &got, nullptr) || !got)
                {
                    break;
                }
                pending.append(data, got);
                size_t end;
                while ((end = pending.find('\n')) != std::string::npos)
                {
                    const auto line = strsHAL_Adb_StripCr(pending.substr(0, end));
                    pending.erase(0, end + 1);
                    if (line.rfind(marker, 0) != 0)
                    {
                        continue;
                    }
                    const auto status = line.substr(marker.size());
                    if (status == "0")
                    {
                        return SONETTE_OK;
                    }
                    reason = "Android input 执行失败，退出码 " + status;
                    return SONETTE_ERR_IO;
                }
                if (pending.size() > 4096)
                {
                    pending.clear();
                }
            }
            if (::GetTickCount64() >= deadline)
            {
                reason = "等待 adb shell 回执超时，执行结果未知";
                return SONETTE_ERR_TIMEOUT;
            }
            reason = "adb shell 回执中断，执行结果未知";
            return SONETTE_ERR_IO;
        }   /* end of function "s32sHAL_Shell_Execute" */

        /***********************************************************
        * Function:    bsHAL_Shell_IsAlive() const
        * comment:     判断 adb shell 进程是否还活着
        * input:       无
        * output:      true 表示仍在运行
        ***********************************************************/
        bool bsHAL_Shell_IsAlive() const
        {
            if (process == nullptr)
            {
                return false;
            }
            DWORD code = 0;
            if (!::GetExitCodeProcess(process, &code))
            {
                return false;
            }
            return code == STILL_ACTIVE;
        }   /* end of function "bsHAL_Shell_IsAlive" */

        /***********************************************************
        * Function:    vsHAL_Shell_Stop()
        * comment:     关闭管道并等待进程退出，超时后终止进程
        * input:       无
        * output:      无
        * note:        直接 TerminateProcess 会把"最后一次点击"丢在半路
        ***********************************************************/
        void vsHAL_Shell_Stop()
        {
            if (stdout_pipe != nullptr)
            {
                ::CloseHandle(stdout_pipe);
                stdout_pipe = nullptr;
            }
            if (stdin_pipe != nullptr)
            {
                ::CloseHandle(stdin_pipe);
                stdin_pipe = nullptr;
            }
            if (process != nullptr)
            {
                if (::WaitForSingleObject(process, 200) != WAIT_OBJECT_0)
                {
                    ::TerminateProcess(process, 0);
                    ::WaitForSingleObject(process, 200);
                }
                ::CloseHandle(process);
                process = nullptr;
            }
        }   /* end of function "vsHAL_Shell_Stop" */
    };

    /***********************************************************
    * Function:    vsHAL_Shell_Destroy(AdbShell* shell)
    * comment:     释放常驻进程和管道
    * input:       shell-本句柄独占的会话指针
    * output:      无
    ***********************************************************/
    void vsHAL_Shell_Destroy(AdbShell* shell)
    {
        delete shell;
    }   /* end of function "vsHAL_Shell_Destroy" */

    /***********************************************************
    * Function:    s32sHAL_Shell_Open(ShellPtr& shell, const AdbTarget& adb, std::string& error)
    * comment:     创建会话并连接指定设备
    * input:       shell-写回独占会话，adb-目标设备，error-错误描述
    * output:      成功返回 SONETTE_OK，分配失败或连接失败返回负值
    ***********************************************************/
    int32_t s32sHAL_Shell_Open(ShellPtr& shell, const AdbTarget& adb, std::string& error)
    {
        shell.reset(new (std::nothrow) AdbShell());
        if (!shell)
        {
            error = "常驻 shell 内存不足";
            return SONETTE_ERR_STATE;
        }
        return shell->bsHAL_Shell_Start(adb, &error) ? SONETTE_OK : SONETTE_ERR_IO;
    }   /* end of function "s32sHAL_Shell_Open" */

    /***********************************************************
    * Function:    s32sHAL_Shell_Send(AdbShell& shell, const AdbTarget& adb, const std::string& command,
    *                          int32_t duration_ms, std::string& reason)
    * comment:     发送前检查连接，写入一次并等待匹配的回执
    * input:       shell-独占会话，adb-目标设备，command-输入命令，duration_ms-动作时长毫秒数，reason-失败原因
    * output:      SONETTE_OK、SONETTE_ERR_IO 或 SONETTE_ERR_TIMEOUT
    ***********************************************************/
    int32_t s32sHAL_Shell_Send(AdbShell& shell, const AdbTarget& adb, const std::string& command,
                            int32_t duration_ms, std::string& reason)
    {
        if (!shell.bsHAL_Shell_IsAlive() && !shell.bsHAL_Shell_Start(adb, &reason))
        {
            reason = "adb shell 重连失败: " + reason;
            return SONETTE_ERR_IO;
        }

        const int32_t status = shell.s32sHAL_Shell_Execute(command, duration_ms, reason);
        if (status != SONETTE_OK)
        {
            /* 回执中断时操作可能已生效，仅关闭通道，下一次调用再重连。 */
            shell.vsHAL_Shell_Stop();
        }
        return status;
    }   /* end of function "s32sHAL_Shell_Send" */
}   /* namespace sonette::internal */
