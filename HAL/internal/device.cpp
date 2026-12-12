/*********************************************************************************
 * File:    device.cpp
 * Brief:   HAL 内部实现 —— adb 定位、设备探测、常驻 shell、坐标换算、拟人化
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

#ifndef NOMINMAX
#  define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include "device.h"
#include "image.h"


/********************************************************************************/
/********************************static functions********************************/
/********************************************************************************/
namespace
{
    /* 常量 */
    constexpr int       const_DefaultWidth_Ref = 1920;      /* core/constants.py: REF_WIDTH */
    constexpr int       const_DefaultHeight_Ref = 1080;     /* core/constants.py: REF_HEIGHT */
    constexpr double    const_DefaultBoxMargin = 0.2;       /* core/utils.py: random_point_in_box(margin=0.2) */
    constexpr int       const_DefaultJitter = 2;            /* core/control.py: random.randint(-2, 2) */
    constexpr unsigned  const_QueryTimeoutMs = 5000;
    constexpr unsigned  const_ScreencapTimeoutMs = 8000;   /* 截图比查询慢, 留足余量 */
    constexpr unsigned  const_AppTimeoutMs = 15000;        /* monkey 启动应用偶尔要十几秒 */
    constexpr unsigned  const_ForegroundTimeoutMs = 10000; /* dumpsys window 输出较大 */

    /* 复用 sonette::internal 的共享工具 */
    using sonette::internal::u8sHAL_Internal_Fail;

    /***********************************************************
    * Function:    strsHAL_Device_Utf8ToWide(const std::string& text)
    * comment:     UTF-8 → UTF-16, 供 Windows 宽字符 API 使用
    * input:       UTF-8 字符串
    * output:      宽字符串(空输入返回空)
    ***********************************************************/
    std::wstring strsHAL_Device_Utf8ToWide(const std::string& text)
    {
        if (text.empty())
        {
            return {};
        }
        const int size =
            ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
        if (size <= 0)
        {
            return {};
        }
        std::wstring wide(static_cast<size_t>(size), L'\0');
        ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), wide.data(), size);
        return wide;
    }

    /***********************************************************
    * Function:    strsHAL_Device_QuoteArg(const std::wstring& arg)
    * comment:     按 Windows 命令行规则给参数加引号(路径可能含空格, 甚至中文用户名)
    * input:       单个命令行参数
    * output:      必要时加引号并转义反斜杠的参数字符串
    ***********************************************************/
    std::wstring strsHAL_Device_QuoteArg(const std::wstring& arg)
    {
        if (arg.find_first_of(L" \t\"") == std::wstring::npos)
        {
            return arg;
        }
        std::wstring out = L"\"";
        size_t backslashes = 0;
        for (const wchar_t ch : arg)
        {
            if (ch == L'\\')
            {
                ++backslashes;
                continue;
            }
            if (ch == L'"')
            {
                out.append(backslashes * 2 + 1, L'\\');
                out.push_back(L'"');
                backslashes = 0;
                continue;
            }
            out.append(backslashes, L'\\');
            backslashes = 0;
            out.push_back(ch);
        }
        out.append(backslashes * 2, L'\\');
        out.push_back(L'"');
        return out;
    }

    /***********************************************************
    * Function:    bsHAL_Device_PathExists(const std::wstring& path)
    * comment:     判断路径是否是已存在的文件(不是目录)
    * input:       宽字符路径
    * output:      true / false
    ***********************************************************/
    bool bsHAL_Device_PathExists(const std::wstring& path)
    {
        const DWORD attr = ::GetFileAttributesW(path.c_str());
        return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
    }

    /***********************************************************
    * Function:    strsHAL_Device_StripCr(std::string line)
    * comment:     去掉行尾的 \r \n 与空格(adb 输出在 Windows 上带 \r\n)
    * input:       一行文本(按值传入)
    * output:      去掉行尾字符后的文本
    ***********************************************************/
    std::string strsHAL_Device_StripCr(std::string line)
    {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
        {
            line.pop_back();
        }
        return line;
    }

    /***********************************************************
    * Function:    u8sHAL_Device_RunCapture(const std::wstring& command_line, unsigned timeout_ms,
    *                          std::string* out, std::string* error)
    * comment:     运行一条命令行并收集 stdout, 带超时(用于 adb devices / wm size)
    * input:       command_line完整命令行, timeout_ms超时, error错误描述出参
    * output:      进程退出码(>=0); 失败返回 SONETTE_ERR_* 负值, stdout 写入 out
    ***********************************************************/
    int u8sHAL_Device_RunCapture(
        const std::wstring& command_line,
        unsigned timeout_ms,
        std::string* out, std::string* error)
    {
        SECURITY_ATTRIBUTES attr{};
        attr.nLength = sizeof(attr);
        attr.bInheritHandle = TRUE;

        HANDLE read_pipe = nullptr;
        HANDLE write_pipe = nullptr;
        if (!::CreatePipe(&read_pipe, &write_pipe, &attr, 0))
        {
            if (error)
            {
                *error = "CreatePipe 失败";
            }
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
            if (error)
            {
                *error = "打开 NUL 设备失败";
            }
            return SONETTE_ERR_SPAWN;
        }

        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        startup.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        startup.wShowWindow = SW_HIDE;
        startup.hStdInput = nul;
        startup.hStdOutput = write_pipe;
        startup.hStdError = write_pipe;

        PROCESS_INFORMATION proc{};
        std::wstring mutable_cmd = command_line; /* CreateProcessW 需要可写缓冲区 */
        const BOOL created = ::CreateProcessW(
            nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr,
            &startup, &proc);

        ::CloseHandle(write_pipe);
        ::CloseHandle(nul);

        if (!created)
        {
            ::CloseHandle(read_pipe);
            if (error)
            {
                *error = "CreateProcess 失败(error=" + std::to_string(::GetLastError()) + ")";
            }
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
                    if (out)
                    {
                        out->append(buffer, got);
                    }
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
                    if (out)
                    {
                        out->append(buffer, got);
                    }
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
            if (error)
            {
                *error = "adb 命令超时";
            }
            return SONETTE_ERR_TIMEOUT;
        }
        return static_cast<int>(exit_code);
    }

    /***********************************************************
    * Function:    strsHAL_Device_ParseDevices(const std::string& text)
    * comment:     解析 `adb devices` 输出, 取所有状态为 device 的序列号
    * input:       adb devices 的 stdout
    * output:      序列号列表(离线/未授权设备会被跳过)
    ***********************************************************/
    std::vector<std::string> strsHAL_Device_ParseDevices(const std::string& text)
    {
        std::vector<std::string> devices;
        size_t pos = 0;
        bool first_line = true;

        while (pos <= text.size())
        {
            const size_t eol = text.find('\n', pos);
            std::string line =
                strsHAL_Device_StripCr(text.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos));

            if (!first_line && !line.empty())
            {
                const size_t tab = line.find('\t');
                if (tab != std::string::npos)
                {
                    const std::string serial = line.substr(0, tab);
                    std::string state = line.substr(tab + 1);
                    const size_t space = state.find(' ');
                    if (space != std::string::npos)
                    {
                        state = state.substr(0, space);
                    }
                    if (!serial.empty() && state == "device")
                    {
                        devices.push_back(serial);
                    }
                }
            }

            first_line = false;
            if (eol == std::string::npos)
            {
                break;
            }
            pos = eol + 1;
        }
        return devices;
    }

    /***********************************************************
    * Function:    bsHAL_Device_ParseWmSize(const std::string& text, int* width, int* height)
    * comment:     解析 `wm size` 输出, 优先 Override size, 其次 Physical size
    * input:       wm size 的 stdout, 宽高出参
    * output:      true 表示解析成功
    ***********************************************************/
    bool bsHAL_Device_ParseWmSize(
        const std::string& text,
        int* width, int* height)
    {
        const auto try_parse = [&text](const char* key, int* out_w, int* out_h) -> bool {
            const size_t key_pos = text.find(key);
            if (key_pos == std::string::npos)
            {
                return false;
            }
            const size_t colon = text.find(':', key_pos);
            if (colon == std::string::npos)
            {
                return false;
            }
            size_t index = colon + 1;
            while (index < text.size() &&
                   (text[index] == ' ' || text[index] == '\t' || text[index] == '\r'))
            {
                ++index;
            }

            int value_w = 0;
            const size_t start_w = index;
            while (index < text.size() && std::isdigit(static_cast<unsigned char>(text[index])))
            {
                value_w = value_w * 10 + (text[index] - '0');
                ++index;
            }
            if (index == start_w || index >= text.size() || (text[index] != 'x' && text[index] != 'X'))
            {
                return false;
            }
            ++index;

            int value_h = 0;
            const size_t start_h = index;
            while (index < text.size() && std::isdigit(static_cast<unsigned char>(text[index])))
            {
                value_h = value_h * 10 + (text[index] - '0');
                ++index;
            }
            if (index == start_h || value_w <= 0 || value_h <= 0)
            {
                return false;
            }
            *out_w = value_w;
            *out_h = value_h;
            return true;
        };

        if (try_parse("Override size", width, height))
        {
            return true;
        }
        return try_parse("Physical size", width, height);
    }

    /***********************************************************
    * Function:    bsHAL_Device_ResolveAdb(const std::string& explicit_path, std::wstring* out, std::string* error)
    * comment:     定位 adb: 显式路径 → %ADB_PATH% → PATH → 常见模拟器/SDK 目录
    * input:       调用方给的路径(可为空), 结果与错误出参
    * output:      true 表示找到(写入 out)
    ***********************************************************/
    bool bsHAL_Device_ResolveAdb(
        const std::string& explicit_path,
        std::wstring* out, std::string* error)
    {
        /* 1. 显式传入 */
        if (!explicit_path.empty())
        {
            const std::wstring wide = strsHAL_Device_Utf8ToWide(explicit_path);
            if (bsHAL_Device_PathExists(wide))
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

        /* 2. %ADB_PATH%(与 core/capture_backends/adb.py 顺序一致) */
        {
            const DWORD need = ::GetEnvironmentVariableW(L"ADB_PATH", nullptr, 0);
            if (need > 1)
            {
                std::wstring buffer(static_cast<size_t>(need), L'\0');
                const DWORD got = ::GetEnvironmentVariableW(L"ADB_PATH", buffer.data(), need);
                if (got > 0 && got < need)
                {
                    buffer.resize(got);
                    if (bsHAL_Device_PathExists(buffer))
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

        /* 4. 常见安装位置(模拟器自带 / SDK 默认) */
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
            if (bsHAL_Device_PathExists(candidate))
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
    }

    /***********************************************************
    * Function:    strsHAL_Device_BuildAdbCommand(const std::wstring& adb_exe, const std::string& serial,
    *                                const std::wstring& args)
    * comment:     拼一条 adb 命令行(必要时带 -s 序列号)
    * input:       adb路径, 序列号(可为空), 子命令及其参数
    * output:      可直接交给 CreateProcessW 的命令行
    ***********************************************************/
    std::wstring strsHAL_Device_BuildAdbCommand(
        const std::wstring& adb_exe, const std::string& serial, const std::wstring& args)
    {
        std::wstring command_line = strsHAL_Device_QuoteArg(adb_exe);
        if (!serial.empty())
        {
            command_line += L" -s ";
            command_line += strsHAL_Device_QuoteArg(strsHAL_Device_Utf8ToWide(serial));
        }
        command_line += L" ";
        command_line += args;
        return command_line;
    }

    /***********************************************************
    * Function:    u8sHAL_Device_CapturePng(SonetteInput* input)
    * comment:     MAA 的 Encode 通道: adb exec-out screencap -p → WIC 解码
    * input:       input对象
    * output:      SONETTE_OK 或错误码
    * note:        用 exec-out 而不是 shell: 后者会分配 PTY, Windows 上可能把 LF 翻成 CRLF 破坏 PNG
    ***********************************************************/
    int u8sHAL_Device_CapturePng(SonetteInput* input)
    {
        std::string png;
        std::string error;
        const int exit_code = u8sHAL_Device_RunCapture(
            strsHAL_Device_BuildAdbCommand(input->adb_exe, input->serial, L"exec-out screencap -p"),
            const_ScreencapTimeoutMs, &png, &error);

        if (exit_code < 0)
        {
            return u8sHAL_Internal_Fail(
                input, exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "截图命令失败: " + error);
        }
        if (exit_code != 0)
        {
            return u8sHAL_Internal_Fail(
                input, SONETTE_ERR_IO, "adb screencap -p 返回 " + std::to_string(exit_code));
        }
        if (png.size() < 8)
        {
            return u8sHAL_Internal_Fail(
                input, SONETTE_ERR_IO,
                "截图数据为空或过短(" + std::to_string(png.size()) + " 字节), 设备可能已断开");
        }

        int width = 0;
        int height = 0;
        if (!sonette::internal::bsHAL_Image_DecodePng(
                reinterpret_cast<const unsigned char*>(png.data()), png.size(), &width, &height,
                &input->frame_buffer))
        {
            return u8sHAL_Internal_Fail(
                input, SONETTE_ERR_IO,
                "PNG 解码失败(" + std::to_string(png.size()) + " 字节, PNG 魔数不匹配?)");
        }
        input->frame_width = width;
        input->frame_height = height;
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    u8sHAL_Device_CaptureRaw(SonetteInput* input)
    * comment:     MAA 的 Raw 通道: adb exec-out screencap(不带 -p) → 解析原始帧头
    * input:       input对象
    * output:      SONETTE_OK 或错误码
    * note:        尺寸必须与 wm size 一致, 否则视为该通道不可用(避免半残的原始帧被 benchmark 选中)
    ***********************************************************/
    int u8sHAL_Device_CaptureRaw(SonetteInput* input)
    {
        std::string raw;
        std::string error;
        const int exit_code = u8sHAL_Device_RunCapture(
            strsHAL_Device_BuildAdbCommand(input->adb_exe, input->serial, L"exec-out screencap"),
            const_ScreencapTimeoutMs, &raw, &error);

        if (exit_code < 0)
        {
            return u8sHAL_Internal_Fail(
                input, exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "原始截图命令失败: " + error);
        }
        if (exit_code != 0)
        {
            return u8sHAL_Internal_Fail(
                input, SONETTE_ERR_IO, "adb screencap 返回 " + std::to_string(exit_code));
        }

        int width = 0;
        int height = 0;
        if (!sonette::internal::bsHAL_Image_DecodeRawScreencap(
                reinterpret_cast<const unsigned char*>(raw.data()), raw.size(), &width, &height,
                &input->frame_buffer))
        {
            return u8sHAL_Internal_Fail(
                input, SONETTE_ERR_IO, "原始帧解析失败(头格式或像素格式不认识)");
        }
        if (width != input->device_width || height != input->device_height)
        {
            /* 不是错误: wm size 报的是物理分辨率(可能是竖屏), 游戏强制横屏时真实帧会转置。
             * 尺寸以帧为准, 由 ScreencapFrame 统一更新。 */
            input->frame_width = width;
            input->frame_height = height;
            return SONETTE_OK;
        }
        input->frame_width = width;
        input->frame_height = height;
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    bsHAL_Device_OpenNemu(SonetteInput* input)
    * comment:     加载 MuMu IPC 库并连接(对应 MAA 的 MumuExtras 通道)
    * input:       input对象
    * output:      true 表示可用
    * note:        DLL 不存在就静默返回 false, 由 benchmark 自动跳过
    ***********************************************************/
    bool bsHAL_Device_OpenNemu(SonetteInput* input)
    {
        if (input->nemu_connected)
        {
            return true;
        }

        const wchar_t* const candidates[] = {
            L"nemu_ipc.dll",
            L"C:\\Program Files\\Netease\\MuMuPlayer-12.0\\shell\\nemu_ipc.dll",
            L"C:\\Program Files\\Netease\\MuMu Player 12\\shell\\nemu_ipc.dll",
            L"C:\\Program Files\\Mumu\\emulator\\nemu_ipc.dll",
            L"C:\\Program Files\\Nemu\\vms\\emulator\\nemu_ipc.dll",
        };

        HMODULE library = nullptr;
        for (const wchar_t* candidate : candidates)
        {
            library = ::LoadLibraryW(candidate);
            if (library != nullptr)
            {
                break;
            }
        }
        if (library == nullptr)
        {
            return false;
        }

        using ConnectFn = int (*)(const char*);
        using ScreencapFn = int (*)(unsigned char*, int*, int*);
        using DisconnectFn = int (*)();

        ConnectFn connect_fn = nullptr;
        ScreencapFn screencap_fn = nullptr;
        DisconnectFn disconnect_fn = nullptr;
        const FARPROC connect_entry = ::GetProcAddress(library, "nemu_connect");
        const FARPROC screencap_entry = ::GetProcAddress(library, "nemu_screencap");
        const FARPROC disconnect_entry = ::GetProcAddress(library, "nemu_disconnect");
        if (connect_entry == nullptr || screencap_entry == nullptr || disconnect_entry == nullptr)
        {
            ::FreeLibrary(library);
            return false;
        }
        std::memcpy(&connect_fn, &connect_entry, sizeof(connect_fn));
        std::memcpy(&screencap_fn, &screencap_entry, sizeof(screencap_fn));
        std::memcpy(&disconnect_fn, &disconnect_entry, sizeof(disconnect_fn));

        const std::string serial = input->serial.empty() ? std::string("127.0.0.1:7555") : input->serial;
        if (connect_fn(serial.c_str()) != 0)
        {
            ::FreeLibrary(library);
            return false;
        }

        input->nemu_library = library;
        input->nemu_connected = true;
        return true;
    }

    /***********************************************************
    * Function:    u8sHAL_Device_CaptureNemu(SonetteInput* input)
    * comment:     MuMu IPC 直读显存(MAA 的 MumuExtras 通道), 延迟通常在 10ms 以内
    * input:       input对象
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int u8sHAL_Device_CaptureNemu(SonetteInput* input)
    {
        if (!bsHAL_Device_OpenNemu(input))
        {
            return u8sHAL_Internal_Fail(input, SONETTE_ERR_IO, "MuMu IPC 不可用");
        }

        using ScreencapFn = int (*)(unsigned char*, int*, int*);
        const FARPROC entry = ::GetProcAddress(static_cast<HMODULE>(input->nemu_library), "nemu_screencap");
        if (entry == nullptr)
        {
            return u8sHAL_Internal_Fail(input, SONETTE_ERR_IO, "nemu_screencap 符号缺失");
        }
        ScreencapFn screencap_fn = nullptr;
        std::memcpy(&screencap_fn, &entry, sizeof(screencap_fn));

        input->frame_buffer.resize(
            static_cast<size_t>(input->device_width) * input->device_height * 3);
        int width = input->device_width;
        int height = input->device_height;
        if (screencap_fn(input->frame_buffer.data(), &width, &height) != 0 || width <= 0 || height <= 0)
        {
            return u8sHAL_Internal_Fail(input, SONETTE_ERR_IO, "nemu_screencap 调用失败");
        }

        input->frame_width = width;
        input->frame_height = height;
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    u8sHAL_Device_CaptureOnce(SonetteInput* input, int method, int* cost_ms)
    * comment:     按指定通道截一帧, 返回耗时(供 auto 选路)
    * input:       input对象, method通道号, cost_ms耗时出参
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int u8sHAL_Device_CaptureOnce(SonetteInput* input, int method, int* cost_ms)
    {
        const auto begin = std::chrono::steady_clock::now();
        int code = SONETTE_OK;
        switch (method)
        {
        case 1: /* Png */
            code = u8sHAL_Device_CapturePng(input);
            break;
        case 2: /* Raw */
            code = u8sHAL_Device_CaptureRaw(input);
            break;
        case 3: /* Nemu */
            code = u8sHAL_Device_CaptureNemu(input);
            break;
        default:
            return SONETTE_ERR_INVALID_ARG;
        }
        const auto end = std::chrono::steady_clock::now();
        if (cost_ms != nullptr)
        {
            *cost_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count());
        }
        return code;
    }

    /***********************************************************
    * Function:    u8sHAL_Device_SelectFastestCapture(SonetteInput* input)
    * comment:     逐个通道实测一次, 选最快的那个(对应 MAA 的 run_simple_screenshot_benchmark)
    * input:       input对象
    * output:      SONETTE_OK 或全部通道都失败的错误码
    ***********************************************************/
    int u8sHAL_Device_SelectFastestCapture(SonetteInput* input)
    {
        int best_method = 0;
        int best_cost = 0;
        for (const int method : { 1, 2, 3 })
        {
            int cost = 0;
            if (u8sHAL_Device_CaptureOnce(input, method, &cost) != SONETTE_OK)
            {
                continue;
            }
            if (best_method == 0 || cost < best_cost)
            {
                best_method = method;
                best_cost = cost;
            }
        }

        if (best_method == 0)
        {
            return u8sHAL_Internal_Fail(input, SONETTE_ERR_IO, "所有截图通道都不可用");
        }

        input->active_method = best_method;
        input->capture_cost_ms = best_cost;
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    u8sHAL_Device_ScreencapFrame(SonetteInput* input, unsigned char* out_bgr,
    *                                           int capacity, int* out_width, int* out_height)
    * comment:     选路 → 截一帧 → 按需拷贝给调用方
    * input:       input对象, out_bgr输出缓冲(可为 NULL), capacity字节容量, 尺寸出参
    * output:      SONETTE_OK / SONETTE_ERR_BUFFER(容量不足) / 其它错误码
    ***********************************************************/
    int u8sHAL_Device_ScreencapFrame(
        SonetteInput* input, unsigned char* out_bgr, int capacity, int* out_width, int* out_height)
    {
        /* Auto 只在第一次截图时测速选路; 选完就固定下来 */
        if (input->capture_method == SONETTE_CAPTURE_AUTO && !input->capture_resolved)
        {
            const int select_code = u8sHAL_Device_SelectFastestCapture(input);
            if (select_code != SONETTE_OK)
            {
                return select_code;
            }
            input->capture_resolved = true;
        }
        else if (input->capture_method != SONETTE_CAPTURE_AUTO)
        {
            input->active_method = input->capture_method;
        }

        /* 注意: 必须用选中的通道重新截一帧。测速过程会把 frame_buffer 留在最后一个
         * 被测通道的画面上, 直接拿来用会出现"选中 PNG 却返回 RAW 尺寸"的错位。 */
        int cost = 0;
        const int code = u8sHAL_Device_CaptureOnce(input, input->active_method, &cost);
        if (code != SONETTE_OK)
        {
            return code;
        }
        input->capture_cost_ms = cost;

        /* 尺寸以帧为准。wm size 给的是物理分辨率, 游戏强制横屏时会转置(如 2160x3840 -> 3840x2160),
         * 不更新的话 tap 的坐标钳制会把 x>device_width 的点截断到屏幕左半, 点击就飞了。 */
        if (input->frame_width > 0 && input->frame_height > 0 &&
            (input->frame_width != input->device_width || input->frame_height != input->device_height))
        {
            input->device_width = input->frame_width;
            input->device_height = input->frame_height;
        }

        if (out_width != nullptr)
        {
            *out_width = input->frame_width;
        }
        if (out_height != nullptr)
        {
            *out_height = input->frame_height;
        }

        const int needed = input->frame_width * input->frame_height * 3;
        if (out_bgr != nullptr)
        {
            if (capacity < needed)
            {
                return u8sHAL_Internal_Fail(
                    input, SONETTE_ERR_BUFFER,
                    "缓冲区不足: 需要 " + std::to_string(needed) + " 字节, 实际 " +
                        std::to_string(capacity));
            }
            std::memcpy(out_bgr, input->frame_buffer.data(), static_cast<size_t>(needed));
        }

        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    u8sHAL_Device_IsAppForeground(SonetteInput* input, const char* package)
    * comment:     解析 dumpsys window 的 mCurrentFocus, 判断目标包名是否在前台
    * input:       input对象, package包名
    * output:      1 在前台 / 0 不在前台 / 负数为错误码
    * note:        不用 `dumpsys | grep` —— 管道经 adb 两层引号传递会被远端 shell 误解析;
    *              直接取整段 dumpsys 在本地按行找, 只跑一次(登录前判定), 开销可接受
    ***********************************************************/
    int u8sHAL_Device_IsAppForeground(SonetteInput* input, const char* package)
    {
        if (package == nullptr || *package == '\0')
        {
            return SONETTE_ERR_INVALID_ARG;
        }

        std::string output;
        std::string error;
        const int exit_code = u8sHAL_Device_RunCapture(
            strsHAL_Device_BuildAdbCommand(input->adb_exe, input->serial, L"shell dumpsys window"),
            const_ForegroundTimeoutMs, &output, &error);

        if (exit_code < 0)
        {
            return u8sHAL_Internal_Fail(
                input, exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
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
    }

    /***********************************************************
    * Function:    u8sHAL_Device_IsAppRunning(SonetteInput* input, const char* package)
    * comment:     用 pidof 判断进程是否在跑
    * input:       input对象, package包名
    * output:      1 在运行 / 0 没运行 / 负数为错误码
    * note:        pidof 找不到进程时退出码是 1, 这属于"没运行"而不是错误;
    *              刻意不用 `dumpsys | grep` —— 经 adb 两层引号传递后管道会被远端 shell 误解析
    ***********************************************************/
    int u8sHAL_Device_IsAppRunning(SonetteInput* input, const char* package)
    {
        if (package == nullptr || *package == '\0')
        {
            return SONETTE_ERR_INVALID_ARG;
        }

        const std::wstring args = L"shell pidof " + strsHAL_Device_Utf8ToWide(package);
        std::string output;
        std::string error;
        const int exit_code = u8sHAL_Device_RunCapture(
            strsHAL_Device_BuildAdbCommand(input->adb_exe, input->serial, args), const_QueryTimeoutMs,
            &output, &error);

        if (exit_code < 0)
        {
            return u8sHAL_Internal_Fail(
                input, exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "pidof 执行失败: " + error);
        }
        if (exit_code != 0)
        {
            /* pidof 用非 0 退出码表示"没有这个进程" */
            input->vsHAL_Device_SetOk();
            return 0;
        }
        return output.find_first_not_of(" \t\r\n") != std::string::npos ? 1 : 0;
    }

    /***********************************************************
    * Function:    u8sHAL_Device_LaunchApp(SonetteInput* input, const char* package)
    * comment:     monkey -p <pkg> -c android.intent.category.LAUNCHER 1 拉起应用
    * input:       input对象, package包名
    * output:      SONETTE_OK 或错误码
    ***********************************************************/    int u8sHAL_Device_LaunchApp(SonetteInput* input, const char* package)
    {
        if (package == nullptr || *package == '\0')
        {
            return SONETTE_ERR_INVALID_ARG;
        }

        const std::wstring args = L"shell monkey -p " + strsHAL_Device_Utf8ToWide(package) +
                                  L" -c android.intent.category.LAUNCHER 1";
        std::string output;
        std::string error;
        const int exit_code = u8sHAL_Device_RunCapture(
            strsHAL_Device_BuildAdbCommand(input->adb_exe, input->serial, args), const_AppTimeoutMs,
            &output, &error);

        if (exit_code < 0)
        {
            return u8sHAL_Internal_Fail(
                input, exit_code == SONETTE_ERR_TIMEOUT ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO,
                "拉起应用失败: " + error);
        }
        if (exit_code != 0)
        {
            return u8sHAL_Internal_Fail(
                input, SONETTE_ERR_IO, "monkey 返回 " + std::to_string(exit_code) + ": " + output);
        }

        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }

}   /* namespace */

/* ─────────────────────────────────────────────────────────────
 * 常驻 adb shell
 * ───────────────────────────────────────────────────────────── */
struct SonetteInput::Shell
{
    HANDLE process = nullptr;    /* adb.exe 进程 */
    HANDLE stdin_pipe = nullptr; /* 写入 adb 的 stdin */

    ~Shell() { vsHAL_Shell_Stop(); }

    /***********************************************************
    * Function:    bsHAL_Shell_Start(const std::wstring& adb_exe, const std::string& serial, std::string* error)
    * comment:     起一个常驻 `adb shell`, 之后每次动作只写一行
    * input:       adb路径, 序列号, 错误描述出参
    * output:      true 表示就绪; 失败时 error 说明原因
    ***********************************************************/
    bool bsHAL_Shell_Start(
        const std::wstring& adb_exe,
        const std::string& serial,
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

        /* stdout/stderr 直接指向 NUL: shell 的 PTY 回显不会填满管道把 adb 阻塞,
         * 也就不需要额外的读取线程 */
        HANDLE nul = ::CreateFileW(
            L"NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &attr, OPEN_EXISTING,
            0, nullptr);
        if (nul == INVALID_HANDLE_VALUE)
        {
            ::CloseHandle(read_pipe);
            ::CloseHandle(write_pipe);
            if (error)
            {
                *error = "打开 NUL 设备失败";
            }
            return false;
        }

        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        startup.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        startup.wShowWindow = SW_HIDE;
        startup.hStdInput = read_pipe;
        startup.hStdOutput = nul;
        startup.hStdError = nul;

        std::wstring command_line = strsHAL_Device_QuoteArg(adb_exe);
        if (!serial.empty())
        {
            command_line += L" -s ";
            command_line += strsHAL_Device_QuoteArg(strsHAL_Device_Utf8ToWide(serial));
        }
        command_line += L" shell";

        PROCESS_INFORMATION proc{};
        const BOOL created = ::CreateProcessW(
            nullptr, command_line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr,
            &startup, &proc);

        ::CloseHandle(read_pipe);
        ::CloseHandle(nul);

        if (!created)
        {
            ::CloseHandle(write_pipe);
            if (error)
            {
                *error = "CreateProcess(adb shell) 失败(error=" + std::to_string(::GetLastError()) + ")";
            }
            return false;
        }

        process = proc.hProcess;
        ::CloseHandle(proc.hThread);
        stdin_pipe = write_pipe;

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
    }

    /***********************************************************
    * Function:    bsHAL_Shell_WriteLine(const std::string& line)
    * comment:     写入一行命令(自动补 \n); 返回 false 表示连接已坏, 需要重连
    * input:       命令文本(不含换行)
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
    }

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
    }

    /***********************************************************
    * Function:    vsHAL_Shell_Stop()
    * comment:     优雅关闭: 先关 stdin 让管道里已写入的命令被消费, 再给 200ms 收尾
    * input:       无
    * output:      无
    * note:        直接 TerminateProcess 会把"最后一次点击"丢在半路
    ***********************************************************/
    void vsHAL_Shell_Stop()
    {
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
    }
};

/* ─────────────────────────────────────────────────────────────
 * 共享机制
 * ───────────────────────────────────────────────────────────── */
namespace sonette::internal
{
    /***********************************************************
    * Function:    u8sHAL_Internal_Fail(SonetteInput* input, int code, const std::string& message)
    * comment:     记录错误并返回错误码
    * input:       input指针对象, 状态码, 描述
    * output:      传入的状态码
    ***********************************************************/
    int u8sHAL_Internal_Fail(SonetteInput* input, int code, const std::string& message)
    {
        return input->u8sHAL_Device_SetError(code, message);
    }

    /***********************************************************
    * Function:    u8sHAL_Internal_Send(SonetteInput* input, const std::string& command)
    * comment:     节流 → 写入常驻 shell → 失败则重连重试一次
    * input:       input指针对象, 命令文本(不含换行)
    * output:      SONETTE_OK / SONETTE_ERR_IO
    ***********************************************************/
    int u8sHAL_Internal_Send(SonetteInput* input, const std::string& command)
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

        if (input->shell != nullptr && input->shell->bsHAL_Shell_WriteLine(command))
        {
            input->last_action = std::chrono::steady_clock::now();
            input->has_last_action = true;
            input->vsHAL_Device_SetOk();
            return SONETTE_OK;
        }

        /* 走到这里说明 shell 已退出(设备掉线 / 模拟器重启), 重连一次 */
        std::string reason;
        if (input->shell == nullptr)
        {
            input->shell = new (std::nothrow) SonetteInput::Shell();
            if (input->shell == nullptr)
            {
                return u8sHAL_Internal_Fail(input, SONETTE_ERR_IO, "无法分配 shell 资源");
            }
        }
        input->shell->vsHAL_Shell_Stop();
        if (!input->shell->bsHAL_Shell_Start(input->adb_exe, input->serial, &reason))
        {
            input->ready = false;
            return u8sHAL_Internal_Fail(input, SONETTE_ERR_IO, "adb shell 重连失败: " + reason);
        }
        if (!input->shell->bsHAL_Shell_WriteLine(command))
        {
            input->ready = false;
            return u8sHAL_Internal_Fail(input, SONETTE_ERR_IO, "写入 adb shell 失败(设备可能已断开)");
        }

        input->last_action = std::chrono::steady_clock::now();
        input->has_last_action = true;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    u8sHAL_Internal_ClampAxis(int value, int limit)
    * comment:     坐标收敛到 [0, limit-1]
    * input:       坐标值, 上限(宽或高)
    * output:      收敛后的坐标
    ***********************************************************/
    int u8sHAL_Internal_ClampAxis(int value, int limit)
    {
        if (limit <= 0)
        {
            return value;
        }
        if (value < 0)
        {
            return 0;
        }
        return value >= limit ? limit - 1 : value;
    }

    /***********************************************************
    * Function:    u8sHAL_Internal_ScaleAxis(int value, int from, int to)
    * comment:     单轴坐标换算
    * input:       坐标值, 源尺寸, 目标尺寸
    * output:      换算后的坐标
    ***********************************************************/
    int u8sHAL_Internal_ScaleAxis(int value, int from, int to)
    {
        if (from <= 0 || to <= 0)
        {
            return value;
        }
        return static_cast<int>(std::llround(
            static_cast<double>(value) * static_cast<double>(to) / static_cast<double>(from)));
    }

    /***********************************************************
    * Function:    vsHAL_Internal_RefToDevice(const SonetteInput* input, int ref_x, int ref_y,
    *                            int* device_x, int* device_y)
    * comment:     参考坐标 → 设备像素(双轴)
    * input:       input指针对象, 参考坐标
    * output:      通过出参返回设备像素
    ***********************************************************/
    void vsHAL_Internal_RefToDevice(const SonetteInput* input, int ref_x, int ref_y, int* device_x, int* device_y)
    {
        *device_x = u8sHAL_Internal_ScaleAxis(ref_x, input->reference_width, input->device_width);
        *device_y = u8sHAL_Internal_ScaleAxis(ref_y, input->reference_height, input->device_height);
    }

    /***********************************************************
    * Function:    vsHAL_Internal_PickInBox(SonetteInput* input, int x1, int y1, int x2, int y2,
    *                          int* out_x, int* out_y)
    * comment:     在框内取中心 60% 的随机点(与 Sonette random_point_in_box 一致)
    * input:       input指针对象, 框的四边
    * output:      通过出参返回随机点
    ***********************************************************/
    void vsHAL_Internal_PickInBox(SonetteInput* input, int x1, int y1, int x2, int y2, int* out_x, int* out_y)
    {
        if (x2 < x1)
        {
            std::swap(x1, x2);
        }
        if (y2 < y1)
        {
            std::swap(y1, y2);
        }

        const double margin_x = (x2 - x1) * const_DefaultBoxMargin;
        const double margin_y = (y2 - y1) * const_DefaultBoxMargin;

        double low_x = x1 + margin_x;
        double high_x = x2 - margin_x;
        double low_y = y1 + margin_y;
        double high_y = y2 - margin_y;

        /* 框太小时退化为中心点 */
        if (high_x < low_x)
        {
            low_x = high_x = (x1 + x2) * 0.5;
        }
        if (high_y < low_y)
        {
            low_y = high_y = (y1 + y2) * 0.5;
        }

        std::uniform_real_distribution<double> distribution_x(low_x, high_x);
        std::uniform_real_distribution<double> distribution_y(low_y, high_y);
        *out_x = static_cast<int>(std::lround(distribution_x(input->rng)));
        *out_y = static_cast<int>(std::lround(distribution_y(input->rng)));
    }

    /***********************************************************
    * Function:    vsHAL_Internal_JitterPoint(SonetteInput* input, int* x, int* y)
    * comment:     叠加 ±jitter 抖动(关闭拟人化时不动)
    * input:       input指针对象, 坐标指针
    * output:      原地修改坐标
    ***********************************************************/
    void vsHAL_Internal_JitterPoint(SonetteInput* input, int* x, int* y)
    {
        if (!input->humanize || input->jitter <= 0)
        {
            return;
        }
        std::uniform_int_distribution<int> distribution(-input->jitter, input->jitter);
        *x += distribution(input->rng);
        *y += distribution(input->rng);
    }

    /***********************************************************
    * Function:    vsHAL_Internal_SettlePoint(SonetteInput* input, int* x, int* y)
    * comment:     抖动 + 收敛到屏幕内, 一步完成
    * input:       input指针对象, 坐标指针
    * output:      原地修改坐标
    ***********************************************************/
    void vsHAL_Internal_SettlePoint(SonetteInput* input, int* x, int* y)
    {
        vsHAL_Internal_JitterPoint(input, x, y);
        *x = u8sHAL_Internal_ClampAxis(*x, input->device_width);
        *y = u8sHAL_Internal_ClampAxis(*y, input->device_height);
    }
}   /* namespace sonette::internal */


/********************************************************************************/
/********************************public interface********************************/
/********************************************************************************/
extern "C"
{
    /***********************************************************
    * Function:    const char* strgHAL_Device_GetSonetteVersion(void)
    * comment:     取 HAL 版本号(启动自检与构建链验收用)
    * input:       无
    * output:      版本字符串(静态存储, 不需要释放), 形如 "0.00"
    ***********************************************************/
    SONETTE_API const char* strgHAL_Device_GetSonetteVersion(void)
    {
        return SONETTE_VERSION_STRING;
    }

    /***********************************************************
    * Function:    SonetteHandle gHAL_Create_Controller(const char* serial, const char* adb_path)
    * comment:     创建控制器并连接设备: 定位 adb → 选设备 → 查分辨率 → 起常驻 shell
    * input:       serial序列号(空则自动选第一台), adb_path路径(空则自动探测)
    * output:      handle; 仅内存不足返回 NULL, 其它失败需查 last_status / last_error
    ***********************************************************/
    SONETTE_API SonetteHandle gHAL_Create_Controller(const char* serial, const char* adb_path)
    {
        auto* input = new (std::nothrow) SonetteInput();
        if (input == nullptr)
        {
            return nullptr;
        }
        input->shell = new (std::nothrow) SonetteInput::Shell();
        if (input->shell == nullptr)
        {
            delete input;
            return nullptr;
        }
        input->jitter = const_DefaultJitter;
        input->reference_width = const_DefaultWidth_Ref;
        input->reference_height = const_DefaultHeight_Ref;

        const std::string serial_arg = serial != nullptr ? serial : "";
        const std::string adb_arg = adb_path != nullptr ? adb_path : "";

        /* 1. 定位 adb */
        if (!bsHAL_Device_ResolveAdb(adb_arg, &input->adb_exe, &input->error))
        {
            input->status = SONETTE_ERR_NO_ADB;
            return input;
        }

        /* 2. 确认设备并确定序列号 */
        {
            /* 2a. TCP 设备(MuMu / LD / 真机无线)必须先 adb connect —— adb devices 不会自动发现它们。
             *     序列号形如 host:port 时直接连; 序列号留空时依次试几个常见的模拟器端口。 */
            if (!serial_arg.empty() && serial_arg.find(':') != std::string::npos)
            {
                std::string connect_output;
                std::string connect_error;
                u8sHAL_Device_RunCapture(
                    strsHAL_Device_BuildAdbCommand(
                        input->adb_exe, "", L"connect " + strsHAL_Device_Utf8ToWide(serial_arg)),
                    const_QueryTimeoutMs, &connect_output, &connect_error);
            }

            std::string output;
            std::string error;
            int code = u8sHAL_Device_RunCapture(
                strsHAL_Device_BuildAdbCommand(input->adb_exe, "", L"devices"), const_QueryTimeoutMs,
                &output, &error);
            if (code < 0)
            {
                input->status = (code == SONETTE_ERR_TIMEOUT) ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_NO_DEVICE;
                input->error = "执行 adb devices 失败: " + error;
                return input;
            }

            std::vector<std::string> devices = strsHAL_Device_ParseDevices(output);

            /* 2b. 没指定序列号且一台设备都没有: 试常见模拟器端口再查一次 */
            if (serial_arg.empty() && devices.empty())
            {
                const wchar_t* const candidates[] = {
                    L"connect 127.0.0.1:16384", /* MuMu 12 */
                    L"connect 127.0.0.1:7555",  /* MuMu 6 / 旧版 */
                    L"connect 127.0.0.1:5555",  /* 通用 adb tcpip */
                    L"connect 127.0.0.1:62001", /* 夜神 */
                    L"connect 127.0.0.1:21503", /* 逍遥 */
                };
                for (const wchar_t* candidate : candidates)
                {
                    std::string connect_output;
                    std::string connect_error;
                    u8sHAL_Device_RunCapture(
                        strsHAL_Device_BuildAdbCommand(input->adb_exe, "", candidate),
                        const_QueryTimeoutMs, &connect_output, &connect_error);
                    if (connect_output.find("connected") != std::string::npos)
                    {
                        break;
                    }
                }
                output.clear();
                error.clear();
                code = u8sHAL_Device_RunCapture(
                    strsHAL_Device_BuildAdbCommand(input->adb_exe, "", L"devices"),
                    const_QueryTimeoutMs, &output, &error);
                devices = strsHAL_Device_ParseDevices(output);
            }

            if (!serial_arg.empty())
            {
                if (std::find(devices.begin(), devices.end(), serial_arg) == devices.end())
                {
                    std::string available;
                    for (const std::string& device : devices)
                    {
                        available += (available.empty() ? "" : ", ") + device;
                    }
                    input->status = SONETTE_ERR_NO_DEVICE;
                    input->error = "指定的设备不在 adb devices 列表中: " + serial_arg +
                                   (available.empty() ? "(当前无可用设备)" : "(可用: " + available + ")");
                    return input;
                }
                input->serial = serial_arg;
            }
            else
            {
                if (devices.empty())
                {
                    input->status = SONETTE_ERR_NO_DEVICE;
                    input->error = "adb devices 中没有状态为 device 的设备";
                    return input;
                }
                input->serial = devices.front(); /* 自动选第一台(与 adb.py 一致) */
            }
        }

        /* 3. 查询分辨率 */
        {
            std::string output;
            std::string error;
            const int code = u8sHAL_Device_RunCapture(
                strsHAL_Device_BuildAdbCommand(input->adb_exe, input->serial, L"shell wm size"), const_QueryTimeoutMs,
                &output, &error);
            if (code < 0)
            {
                input->status = (code == SONETTE_ERR_TIMEOUT) ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO;
                input->error = "查询设备分辨率失败: " + error;
                return input;
            }
            int width = 0;
            int height = 0;
            if (!bsHAL_Device_ParseWmSize(output, &width, &height))
            {
                input->status = SONETTE_ERR_IO;
                input->error = "无法解析 wm size 输出, 请用 u8gHAL_Device_SetSize() 手动指定";
                return input;
            }
            input->device_width = width;
            input->device_height = height;
        }

        /* 4. 起常驻 shell */
        if (!input->shell->bsHAL_Shell_Start(input->adb_exe, input->serial, &input->error))
        {
            input->status = SONETTE_ERR_IO;
            return input;
        }

        input->ready = true;
        input->vsHAL_Device_SetOk();
        return input;
    }

    /***********************************************************
    * Function:    void vHAL_Destroy_Controller(SonetteHandle handle)
    * comment:     释放控制器: 先优雅关闭常驻 shell, 保证已下发的动作落库
    * input:       handle句柄
    * output:      无
    ***********************************************************/
    SONETTE_API void vHAL_Destroy_Controller(SonetteHandle handle)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        if (input == nullptr)
        {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(input->mutex);
            input->ready = false;
            if (input->shell != nullptr)
            {
                input->shell->vsHAL_Shell_Stop();
                delete input->shell;
                input->shell = nullptr;
            }
        }
        delete input;
    }

    /***********************************************************
    * Function:    int u8gHAL_Device_GetLastStatus(SonetteHandle handle)
    * comment:     取最近一次操作的状态码
    * input:       handle句柄
    * output:      SonetteStatus(负数表示失败)
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_GetLastStatus(SonetteHandle handle)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        return input != nullptr ? input->status : SONETTE_ERR_INVALID_ARG;
    }

    /***********************************************************
    * Function:    const char* strgHAL_Device_GetLastError(SonetteHandle handle)
    * comment:     取最近一次错误的描述
    * input:       handle句柄
    * output:      UTF-8 字符串(下次操作前有效)
    ***********************************************************/
    SONETTE_API const char* strgHAL_Device_GetLastError(SonetteHandle handle)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        return input != nullptr ? input->error.c_str() : "";
    }

    /***********************************************************
    * Function:    const char* strgHAL_Device_GetSerial(SonetteHandle handle)
    * comment:     取实际生效的序列号(自动选择后会被填上)
    * input:       handle句柄
    * output:      UTF-8 字符串
    ***********************************************************/
    SONETTE_API const char* strgHAL_Device_GetSerial(SonetteHandle handle)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        return input != nullptr ? input->serial.c_str() : "";
    }

    /***********************************************************
    * Function:    int u8gHAL_Device_GetWidth(SonetteHandle handle)
    * comment:     取设备宽度(来自 adb shell wm size)
    * input:       handle句柄
    * output:      像素宽度
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_GetWidth(SonetteHandle handle)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        return input != nullptr ? input->device_width : 0;
    }

    /***********************************************************
    * Function:    int u8gHAL_Device_GetHeight(SonetteHandle handle)
    * comment:     取设备高度(来自 adb shell wm size)
    * input:       handle句柄
    * output:      像素高度
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_GetHeight(SonetteHandle handle)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        return input != nullptr ? input->device_height : 0;
    }

    /***********************************************************
    * Function:    u8gHAL_Device_Screencap(SonetteHandle handle, unsigned char* out_bgr,
    *                                      int capacity, int* out_width, int* out_height)
    * comment:     截取一帧并解码成 24bpp BGR(行紧密排列, stride = width * 3)
    * input:       handle句柄, out_bgr输出缓冲(传NULL只取尺寸), capacity字节容量,
    *              out_width/out_height尺寸出参(可为NULL)
    * output:      SONETTE_OK / SONETTE_ERR_BUFFER(容量不足, 尺寸已写入) / 其它错误
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_Screencap(
        SonetteHandle handle,
        unsigned char* out_bgr,
        int capacity,
        int* out_width,
        int* out_height)
    {
        return sonette::internal::u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            return u8sHAL_Device_ScreencapFrame(input, out_bgr, capacity, out_width, out_height);
        });
    }

    /***********************************************************
    * Function:    u8gHAL_Device_SetScreencapMethod(SonetteHandle handle, int method)
    * comment:     指定截图通道; AUTO 表示下次截图时实测选最快
    * input:       handle句柄, method见 SonetteCaptureMethod
    * output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_SetScreencapMethod(SonetteHandle handle, int method)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        if (input == nullptr || method < SONETTE_CAPTURE_AUTO || method > SONETTE_CAPTURE_NEMU)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->capture_method = method;
        input->capture_resolved = false; /* 重新选路 */
        if (method != SONETTE_CAPTURE_AUTO)
        {
            input->active_method = method;
        }
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    u8gHAL_Device_GetScreencapMethod(SonetteHandle handle)
    * comment:     当前实际使用的截图通道
    * input:       handle句柄
    * output:      SonetteCaptureMethod
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_GetScreencapMethod(SonetteHandle handle)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        return input != nullptr ? input->active_method : SONETTE_ERR_INVALID_ARG;
    }

    /***********************************************************
    * Function:    u8gHAL_Device_GetScreencapCost(SonetteHandle handle)
    * comment:     上次截图耗时(毫秒), 供上层做截图节流
    * input:       handle句柄
    * output:      毫秒
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_GetScreencapCost(SonetteHandle handle)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        return input != nullptr ? input->capture_cost_ms : 0;
    }

    /***********************************************************
    * Function:    u8gHAL_Device_IsAppRunning(SonetteHandle handle, const char* package)
    * comment:     判断指定包名的进程是否在跑
    * input:       handle句柄, package包名
    * output:      1 在运行 / 0 没运行 / 负数为错误码
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_IsAppRunning(SonetteHandle handle, const char* package)
    {
        return sonette::internal::u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            return u8sHAL_Device_IsAppRunning(input, package);
        });
    }

    /***********************************************************
    * Function:    u8gHAL_Device_IsAppForeground(SonetteHandle handle, const char* package)
    * comment:     判断目标包名是否在前台(取 mCurrentFocus 行)
    * input:       handle句柄, package包名
    * output:      1 在前台 / 0 不在前台 / 负数为错误码
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_IsAppForeground(SonetteHandle handle, const char* package)
    {
        return sonette::internal::u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            return u8sHAL_Device_IsAppForeground(input, package);
        });
    }

    /***********************************************************
    * Function:    u8gHAL_Device_LaunchApp(SonetteHandle handle, const char* package)
    * comment:     拉起应用(monkey LAUNCHER); 已在运行时相当于切到前台
    * input:       handle句柄, package包名
    * output:      SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_LaunchApp(SonetteHandle handle, const char* package)
    {
        return sonette::internal::u8sHAL_Internal_WithReady(handle, [=](SonetteInput* input) {
            return u8sHAL_Device_LaunchApp(input, package);
        });
    }

    /***********************************************************
    * Function:    u8gHAL_Device_SetSize(SonetteHandle handle, int width, int height)
    * comment:     覆盖设备分辨率(默认自动探测)
    * input:       handle句柄, width/height像素尺寸
    * output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_SetSize(
        SonetteHandle handle,
        int width, int height)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        if (input == nullptr || width <= 0 || height <= 0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->device_width = width;
        input->device_height = height;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    u8gHAL_Device_SetReference(SonetteHandle handle, int width, int height)
    * comment:     设置参考坐标系, 影响所有 _ref 接口
    * input:       handle句柄, width/height参考分辨率
    * output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_SetReference(
        SonetteHandle handle,
        int width, int height)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        if (input == nullptr || width <= 0 || height <= 0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->reference_width = width;
        input->reference_height = height;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    u8gHAL_Device_SetHumanize(SonetteHandle handle, int enable, int jitter_px)
    * comment:     设置拟人化开关与抖动半径
    * input:       handle句柄, enable(0关闭), jitter_px抖动半径
    * output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_SetHumanize(
        SonetteHandle handle,
        int enable, int jitter_px)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        if (input == nullptr || jitter_px < 0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->humanize = enable != 0;
        input->jitter = jitter_px;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    int u8gHAL_Device_SetMinInterval(SonetteHandle handle, int milliseconds)
    * comment:     设置两次动作之间的最小间隔
    * input:       handle句柄, milliseconds毫秒(0表示不限制)
    * output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_SetMinInterval(SonetteHandle handle, int milliseconds)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        if (input == nullptr || milliseconds < 0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->min_interval_ms = milliseconds;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    int u8gHAL_Device_SetSwipeMinDistance(SonetteHandle handle, int pixels)
    * comment:     设置滑动端点距离下限, 小于该值不下发
    * input:       handle句柄, pixels像素
    * output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_SetSwipeMinDistance(SonetteHandle handle, int pixels)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        if (input == nullptr || pixels < 0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->swipe_min_distance = pixels;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    int u8gHAL_Device_SetSwipeDurationScale(SonetteHandle handle, double scale)
    * comment:     设置滑动时长倍率(默认 2.5, adb 的 input swipe 需要放慢才生效)
    * input:       handle句柄, scale倍率(0, 100]
    * output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int u8gHAL_Device_SetSwipeDurationScale(SonetteHandle handle, double scale)
    {
        auto* input = reinterpret_cast<SonetteInput*>(handle);
        if (input == nullptr || !(scale > 0.0) || scale > 100.0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->swipe_duration_scale = scale;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }
}   /* extern C */
