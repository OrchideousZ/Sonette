/*********************************************************************************
 * File     : adb_client.cpp
 * Brief    : ADB 定位、命令行构造与单次调用
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous(feat.DeepSeek V4.1-Flash-1017)
 * Date     : 26/12/30
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <iterator>
#include <vector>
#include <windows.h>
/* User */
#include "common/text.h"
#include "transport/adb_client.h"
#include "transport/process_win32.h"

/********************************static functions********************************/
namespace
{
    /***********************************************************
    * Function  : strsHAL_Adb_QuoteArg(const std::wstring& arg)
    * comment   : 按Windows命令行规则给参数加引号(路径可能含空格, 甚至中文用户名)
    * input     : arg-单个命令行参数
    * output    : 必要时加引号并转义反斜杠的参数字符串
    ***********************************************************/
    std::wstring strsHAL_Adb_QuoteArg(const std::wstring& arg)
    {
        /* 如果参数里不含空格、制表符、双引号，直接返回原串 */
        if (arg.find_first_of(L" \t\"") == std::wstring::npos)
        {
            return arg;
        }

        /* 含特殊字符时，按Microsoft的CommandLineToArgvW逆规则转义 */
        std::wstring out = L"\"";
        size_t backslashes = 0;
        for (const wchar_t ch : arg)
        {
            /* 遇到\就累加计数器 */
            if (ch == L'\\')
            {
                ++backslashes;
                continue;
            }
            /* 遇到"时，先输出backslashes*2+1个反斜杠，再输出"，然后重置计数器 */
            if (ch == L'"')
            {
                out.append(backslashes * 2 + 1, L'\\');
                out.push_back(L'"');
                backslashes = 0;
                continue;
            }
            /* 遇到普通字符时，把之前累积的反斜杠原样输出，再输出当前字符 */
            out.append(backslashes, L'\\');
            backslashes = 0;
            out.push_back(ch);
        }
        /* 循环结束后，把剩余的反斜杠翻倍输出，最后输出" */
        out.append(backslashes * 2, L'\\');
        out.push_back(L'"');
        return out;
    }   /* end of function "strsHAL_Adb_QuoteArg" */

    /***********************************************************
    * Function  : bsHAL_Adb_PathExists(const std::wstring& path)
    * comment   : 判断路径是否是已存在的文件(不是目录)
    * input     : path-待检查的文件路径
    * output    : true / false
    ***********************************************************/
    bool bsHAL_Adb_PathExists(const std::wstring& path)
    {
        /* 查询文件属性 */
        const DWORD attr = ::GetFileAttributesW(path.c_str());
        return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
    }   /* end of function "bsHAL_Adb_PathExists" */
}   /* namespace */


/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : strsHAL_Adb_StripCr(std::string line)
    * comment   : 去掉行尾的 \r \n 与空格(adb 输出在 Windows 上带 \r\n)
    * input     : line-单行文本
    * output    : 去掉行尾字符后的文本
    ***********************************************************/
    std::string strsHAL_Adb_StripCr(std::string line)
    {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
        {
            line.pop_back();
        }
        return line;
    }   /* end of function "strsHAL_Adb_StripCr" */

    /***********************************************************
    * Function  : bsHAL_Adb_ResolveAdb(const std::string& explicit_path, std::wstring* out, std::string* error)
    * comment   : 定位 adb: 显式路径 → %ADB_PATH% → PATH → 常见模拟器/SDK 目录
    * input     : explicit_path-指定路径，可为空，out-路径输出指针，error-错误信息输出指针
    * output    : 找到可用程序时返回 true
    ***********************************************************/
    bool bsHAL_Adb_ResolveAdb(
        const std::string& explicit_path,
        std::wstring* out, std::string* error)
    {
        /* 1. 显式传入 */
        if (!explicit_path.empty())
        {
            /* 用户指定了adb路径，转成UTF-16后检查是否存在 */
            const std::wstring wide = strsHAL_Text_Utf8ToWide(explicit_path);
            if (bsHAL_Adb_PathExists(wide))
            {
                *out = wide;
                return true;
            }
            if (error)
            {
                *error = "指定的 adb 不存在: " + explicit_path;
            }
            return false;
        }

        /* 2. %ADB_PATH% */
        {
            /* 获取所需缓冲区大小 */
            const DWORD need = ::GetEnvironmentVariableW(L"ADB_PATH", nullptr, 0);
            if (need > 1)
            {
                std::wstring buffer(static_cast<size_t>(need), L'\0');
                const DWORD got = ::GetEnvironmentVariableW(L"ADB_PATH", buffer.data(), need);
                if (got > 0 && got < need)
                {
                    buffer.resize(got);
                    if (bsHAL_Adb_PathExists(buffer))
                    {
                        *out = buffer;
                        return true;
                    }
                }
            }
        }

        /* 3. PATH */
        {
            wchar_t buffer[MAX_PATH * 2] = {};
            const DWORD got = ::SearchPathW(
                nullptr, L"adb.exe", nullptr, static_cast<DWORD>(std::size(buffer)), buffer, nullptr);
            if (got > 0 && got < std::size(buffer))
            {
                *out = std::wstring(buffer, got);
                return true;
            }
        }

        /* 4. 常见安装位置(模拟器自带/SDK 默认) */
        std::vector<std::wstring> candidates;
        {
            wchar_t local_app_data[MAX_PATH] = {};
            if (::GetEnvironmentVariableW(L"LOCALAPPDATA", local_app_data, MAX_PATH) > 0)
            {
                candidates.emplace_back(
                    std::wstring(local_app_data) + L"\\Android\\Sdk\\platform-tools\\adb.exe");
            }
        }
        candidates.emplace_back(L"C:\\platform-tools\\adb.exe");
        candidates.emplace_back(L"C:\\Program Files\\Netease\\MuMuPlayer-12.0\\shell\\adb.exe");
        candidates.emplace_back(L"C:\\Program Files\\Netease\\MuMu Player 12\\shell\\adb.exe");
        candidates.emplace_back(L"D:\\Program Files\\Netease\\MuMuPlayer-12.0\\shell\\adb.exe");
        candidates.emplace_back(L"C:\\LDPlayer\\LDPlayer9\\adb.exe");
        candidates.emplace_back(L"D:\\LDPlayer\\LDPlayer9\\adb.exe");
        candidates.emplace_back(L"C:\\Program Files\\Nox\\bin\\adb.exe");

        for (const std::wstring& candidate : candidates)
        {
            if (bsHAL_Adb_PathExists(candidate))
            {
                *out = candidate;
                return true;
            }
        }

        if (error)
        {
            *error = "未找到 adb: 请设置环境变量 ADB_PATH, 或把 adb 加入 PATH, 或显式传入路径";
        }
        return false;
    }   /* end of function "bsHAL_Adb_ResolveAdb" */

    /***********************************************************
    * Function  : strsHAL_Adb_BuildAdbCommand(const std::wstring& adb_exe, const std::string& serial,
    *                                const std::wstring& args)
    * comment   : 拼一条adb命令行
    * input     : adb_exe-程序路径，serial-设备序列号，可为空，args-子命令与参数
    * output    : 可直接交给 CreateProcessW 的命令行
    ***********************************************************/
    std::wstring strsHAL_Adb_BuildAdbCommand(
        const std::wstring& adb_exe, const std::string& serial, const std::wstring& args)
    {
        std::wstring command_line = strsHAL_Adb_QuoteArg(adb_exe);
        if (!serial.empty())
        {
            command_line += L" -s ";
            command_line += strsHAL_Adb_QuoteArg(strsHAL_Text_Utf8ToWide(serial));
        }
        command_line += L" ";
        command_line += args;
        return command_line;
    }   /* end of function "strsHAL_Adb_BuildAdbCommand" */

    /***********************************************************
    * Function  : s32sHAL_Adb_Run(const AdbTarget& adb, const std::wstring& args, uint32_t timeout_ms,
    *                          std::string& output, std::string& error, bool binary)
    * comment   : 按目标设备执行一次ADB命令
    * input     : adb-程序与目标设备，args-命令参数，timeout_ms-超时毫秒数，output-命令输出，error-错误描述，binary-是否仅收集标准输出
    * output    : 进程退出码，负值表示执行失败
    ***********************************************************/
    int32_t s32sHAL_Adb_Run(const AdbTarget& adb, const std::wstring& args, uint32_t timeout_ms,
                            std::string& output, std::string& error, bool binary)
    {
        /* 清空输出和错误字符串 */
        output.clear();
        error.clear();
        return s32sHAL_Process_Run(strsHAL_Adb_BuildAdbCommand(adb.exe, adb.serial, args),
                                  timeout_ms, output, error, binary);
    }   /* end of function "s32sHAL_Adb_Run" */
}   /* namespace sonette::internal */
/* end of file "adb_client.cpp" */