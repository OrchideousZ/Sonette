/*********************************************************************************
 * File:    controller.cpp
 * Brief:   设备选择、初始分辨率与控制器生命周期
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <new>
#include <vector>
/* User */
#include "common/text.h"
#include "device/controller.h"
#include "transport/adb_client.h"

/********************************static functions********************************/
namespace
{
    using sonette::internal::s32sHAL_Adb_Run;
    using sonette::internal::strsHAL_Adb_StripCr;
    using sonette::internal::strsHAL_Text_Utf8ToWide;
    using sonette::internal::u32sHAL_Adb_QueryTimeoutMs;

    /***********************************************************
    * Function:    esHAL_Device_ParseDevices(const std::string& text)
    * comment:     解析 `adb devices` 输出, 取所有状态为 device 的序列号
    * input:       text-设备列表文本
    * output:      序列号列表(离线/未授权设备会被跳过)
    ***********************************************************/
    std::vector<std::string> esHAL_Device_ParseDevices(const std::string& text)
    {
        std::vector<std::string> devices;
        size_t pos = 0;
        bool first_line = true;

        while (pos <= text.size())
        {
            const size_t eol = text.find('\n', pos);
            std::string line =
                strsHAL_Adb_StripCr(text.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos));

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
    }   /* end of function "esHAL_Device_ParseDevices" */

    /***********************************************************
    * Function:    bsHAL_Device_ParseWmSize(const std::string& text, int32_t* width, int32_t* height)
    * comment:     解析 `wm size` 输出, 优先 Override size, 其次 Physical size
    * input:       text-分辨率文本，width-宽度输出指针，height-高度输出指针
    * output:      true 表示解析成功
    ***********************************************************/
    bool bsHAL_Device_ParseWmSize(
        const std::string& text,
        int32_t* width, int32_t* height)
    {
        const auto try_parse = [&text](const char* key, int32_t* out_w, int32_t* out_h) -> bool {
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

            int32_t value_w = 0;
            const size_t start_w = index;
            while (index < text.size() && std::isdigit(static_cast<uint8_t>(text[index])))
            {
                value_w = value_w * 10 + (text[index] - '0');
                ++index;
            }
            if (index == start_w || index >= text.size() || (text[index] != 'x' && text[index] != 'X'))
            {
                return false;
            }
            ++index;

            int32_t value_h = 0;
            const size_t start_h = index;
            while (index < text.size() && std::isdigit(static_cast<uint8_t>(text[index])))
            {
                value_h = value_h * 10 + (text[index] - '0');
                ++index;
            }
            if (index == start_h || value_w <= 0 || value_h <= 0)
            {
                return false;
            }
            /* 仅在宽高均有效时写回解析结果。 */
            *out_w = value_w;
            *out_h = value_h;
            return true;
        };

        if (try_parse("Override size", width, height))
        {
            return true;
        }
        return try_parse("Physical size", width, height);
    }   /* end of function "bsHAL_Device_ParseWmSize" */

    /***********************************************************
    * Function:    s32sHAL_Device_Select(SonetteInput* input, const std::string& serial)
    * comment:     从在线设备中选择目标，指定序列号时禁止替换为其他设备
    * input:       input-待初始化的控制器，serial-目标序列号，空时自动选择
    * output:      成功返回 SONETTE_OK，失败返回设备或超时错误
    ***********************************************************/
    int32_t s32sHAL_Device_Select(SonetteInput* input, const std::string& serial)
    {
        std::string output;
        std::string error;
        if (serial.find(':') != std::string::npos)
        {
            s32sHAL_Adb_Run(input->adb, L"connect " + strsHAL_Text_Utf8ToWide(serial),
                           u32sHAL_Adb_QueryTimeoutMs, output, error);
        }

        int32_t code = s32sHAL_Adb_Run(input->adb, L"devices", u32sHAL_Adb_QueryTimeoutMs, output, error);
        if (code < 0)
        {
            return input->s32sHAL_Device_SetError(
                code == SONETTE_ERR_TIMEOUT ? code : SONETTE_ERR_NO_DEVICE, "执行 adb devices 失败: " + error);
        }
        auto devices = esHAL_Device_ParseDevices(output);
        if (serial.empty() && devices.empty())
        {
            /* 未指定目标且没有在线设备时，再尝试本地模拟器的常见端口。 */
            const wchar_t* const candidates[] = {
                L"connect 127.0.0.1:16384", /* MuMu 12 */
                L"connect 127.0.0.1:7555",  /* MuMu 6 / 旧版 */
                L"connect 127.0.0.1:5555",  /* 通用 adb tcpip */
                L"connect 127.0.0.1:62001", /* 夜神 */
                L"connect 127.0.0.1:21503", /* 逍遥 */
            };
            for (const wchar_t* candidate : candidates)
            {
                s32sHAL_Adb_Run(input->adb, candidate, u32sHAL_Adb_QueryTimeoutMs, output, error);
                if (output.find("connected") != std::string::npos)
                {
                    break;
                }
            }
            code = s32sHAL_Adb_Run(input->adb, L"devices", u32sHAL_Adb_QueryTimeoutMs, output, error);
            if (code < 0)
            {
                return input->s32sHAL_Device_SetError(
                    code == SONETTE_ERR_TIMEOUT ? code : SONETTE_ERR_NO_DEVICE, "执行 adb devices 失败: " + error);
            }
            devices = esHAL_Device_ParseDevices(output);
        }

        if (!serial.empty() && std::find(devices.begin(), devices.end(), serial) == devices.end())
        {
            std::string available;
            for (const auto& device : devices)
            {
                available += (available.empty() ? "" : ", ") + device;
            }
            return input->s32sHAL_Device_SetError(
                SONETTE_ERR_NO_DEVICE, "指定的设备不在 adb devices 列表中: " + serial +
                (available.empty() ? "(当前无可用设备)" : "(可用: " + available + ")"));
        }
        if (devices.empty())
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_NO_DEVICE, "adb devices 中没有状态为 device 的设备");
        }
        input->adb.serial = serial.empty() ? devices.front() : serial;
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Device_Select" */

    /***********************************************************
    * Function:    s32sHAL_Device_QuerySize(SonetteInput* input)
    * comment:     查询选定设备的初始分辨率
    * input:       input-写回初始宽高的控制器
    * output:      成功返回 SONETTE_OK，失败返回超时或 IO 错误
    ***********************************************************/
    int32_t s32sHAL_Device_QuerySize(SonetteInput* input)
    {
        std::string output;
        std::string error;
        const int32_t code = s32sHAL_Adb_Run(
            input->adb, L"shell wm size", u32sHAL_Adb_QueryTimeoutMs, output, error);
        if (code < 0)
        {
            return input->s32sHAL_Device_SetError(
                code == SONETTE_ERR_TIMEOUT ? code : SONETTE_ERR_IO, "查询设备分辨率失败: " + error);
        }
        if (!bsHAL_Device_ParseWmSize(output, &input->device_width, &input->device_height))
        {
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, "无法解析 wm size 输出");
        }
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Device_QuerySize" */
}   /* namespace */

/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function:    psHAL_Device_Create(const char* serial, const char* adb_path)
    * comment:     初始化控制器，保留失败句柄供调用方查询原因
    * input:       serial-设备序列号，可为空，adb_path-程序路径，可为空
    * output:      控制器句柄，内存不足时为空
    ***********************************************************/
    SonetteHandle psHAL_Device_Create(const char* serial, const char* adb_path)
    {
        auto* input = new (std::nothrow) SonetteInput();
        if (!input)
        {
            return nullptr;
        }

        /* 空指针与空字符串均表示自动选择。连接后固定目标供所有通道共用。 */
        if (!bsHAL_Adb_ResolveAdb(adb_path ? adb_path : "", &input->adb.exe, &input->error))
        {
            input->status = SONETTE_ERR_NO_ADB;
            return input;
        }
        if (s32sHAL_Device_Select(input, serial ? serial : "") != SONETTE_OK ||
            s32sHAL_Device_QuerySize(input) != SONETTE_OK)
        {
            return input;
        }

        input->status = s32sHAL_Shell_Open(input->shell, input->adb, input->error);
        if (!input->shell)
        {
            delete input;
            return nullptr;
        }
        input->ready = input->status == SONETTE_OK;
        return input;
    }   /* end of function "psHAL_Device_Create" */

    /***********************************************************
    * Function:    vsHAL_Device_Destroy(SonetteHandle handle)
    * comment:     停止接收动作并释放控制器独占资源
    * input:       handle-控制器句柄，允许为空
    * output:      无
    ***********************************************************/
    void vsHAL_Device_Destroy(SonetteHandle handle)
    {
        if (!handle)
        {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(handle->mutex);
            handle->ready = false;
        }
        /* 离开锁的作用域后再销毁互斥量、截图连接与常驻会话。 */
        delete handle;
    }   /* end of function "vsHAL_Device_Destroy" */
}   /* namespace sonette::internal */
