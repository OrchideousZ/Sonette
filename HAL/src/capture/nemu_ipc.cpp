/*********************************************************************************
 * File:    nemu_ipc.cpp
 * Brief:   MuMu 实例匹配、IPC 生命周期与像素转换
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <windows.h>
/* User */
#include "capture/capture_backend.h"
#include "device/controller.h"

/********************************static functions********************************/
namespace
{
    namespace fs = std::filesystem;

    /***********************************************************
    * Function:    s32sHAL_Nemu_FindInstance(const fs::path& root, const std::string& serial)
    * comment:     按本机转发端口唯一匹配模拟器实例
    * input:       root-安装目录，serial-设备序列号
    * output:      实例编号，无法唯一匹配时返回 -1
    ***********************************************************/
    int32_t s32sHAL_Nemu_FindInstance(const fs::path& root, const std::string& serial)
    {
        if (serial.rfind("127.0.0.1:", 0) != 0 && serial.rfind("localhost:", 0) != 0)
        {
            return -1;
        }
        const auto port = serial.substr(serial.find(':') + 1);
        if (port.empty() || port.size() > 5 || port.find_first_not_of("0123456789") != std::string::npos)
        {
            return -1;
        }
        const auto attr = "hostport=\"" + port + "\"";
        int32_t match = -1;
        std::error_code ec;
        for (fs::directory_iterator it(root / "vms", ec), end; !ec && it != end; it.increment(ec))
        {
            const auto name = it->path().filename().wstring();
            const std::wstring prefix = L"MuMuPlayer-12.0-";
            if (name.rfind(prefix, 0) != 0)
            {
                continue;
            }
            const auto id = name.substr(prefix.size());
            if (id.empty() || id.size() > 5 || id.find_first_not_of(L"0123456789") != std::wstring::npos)
            {
                continue;
            }
            std::ifstream config(it->path() / (name + L".nemu"));
            std::string line;
            while (std::getline(config, line))
            {
                if (line.find("<Forwarding ") != std::string::npos &&
                    line.find("guestport=\"5555\"") != std::string::npos && line.find(attr) != std::string::npos)
                {
                    if (match >= 0)
                    {
                        return -1;
                    }
                    match = std::stoi(id);
                    break;
                }
            }
        }
        return ec ? -1 : match;
    }   /* end of function "s32sHAL_Nemu_FindInstance" */
}   /* namespace */

/********************************global interface********************************/
namespace sonette::internal
{
    struct NemuSession
    {
        HMODULE library = nullptr;
        int32_t connection = 0;
        int32_t (*connect)(const wchar_t*, int32_t) = nullptr;
        int32_t (*capture)(int32_t, int32_t, int32_t, int32_t*, int32_t*, uint8_t*) = nullptr;
        void (*disconnect)(int32_t) = nullptr;
        std::vector<uint8_t> rgba;

        /***********************************************************
        * Function:    ~NemuSession()
        * comment:     断开有效连接后卸载 SDK
        * input:       无
        * output:      无
        ***********************************************************/
        ~NemuSession()
        {
            if (connection > 0)
            {
                disconnect(connection);
            }
            if (library)
            {
                FreeLibrary(library);
            }
        }   /* end of function "~NemuSession" */

        /***********************************************************
        * Function:    bsHAL_Nemu_Resolve(const char* name, Fn& fn)
        * comment:     解析 SDK 函数地址
        * input:       name-导出名称指针，fn-写回对应类型的函数指针
        * output:      成功时返回 true
        ***********************************************************/
        template<class Fn>
        bool bsHAL_Nemu_Resolve(const char* name, Fn& fn)
        {
            const FARPROC proc = GetProcAddress(library, name);
            static_assert(sizeof(fn) == sizeof(proc));
            std::memcpy(&fn, &proc, sizeof(fn));
            return proc != nullptr;
        }   /* end of function "bsHAL_Nemu_Resolve" */
    };

    /***********************************************************
    * Function:    vsHAL_Nemu_Destroy(NemuSession* session)
    * comment:     断开 IPC 并释放 SDK
    * input:       session-独占会话指针
    * output:      无
    ***********************************************************/
    void vsHAL_Nemu_Destroy(NemuSession* session)
    {
        delete session;
    }   /* end of function "vsHAL_Nemu_Destroy" */

    /***********************************************************
    * Function:    s32sHAL_Capture_Nemu(SonetteInput* input)
    * comment:     通过 MuMu IPC 截图并翻转为顶向下的 BGR
    * input:       input-持有会话、帧缓存和尺寸的控制器
    * output:      SONETTE_OK 或 SONETTE_ERR_IO
    ***********************************************************/
    int32_t s32sHAL_Capture_Nemu(SonetteInput* input)
    {
        auto fail = [input](const char* reason) {
            input->capture.nemu.reset();
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, reason);
        };
        if (!input->capture.nemu)
        {
            std::error_code ec;
            const auto shell = fs::absolute(input->adb.exe, ec).parent_path();
            const auto root = shell.parent_path();
            if (ec || shell.filename() != L"shell")
            {
                return fail("MuMu IPC 需要使用安装目录下的 shell/adb.exe");
            }
            const int32_t instance = s32sHAL_Nemu_FindInstance(root, input->adb.serial);
            if (instance < 0)
            {
                return fail("MuMu IPC 无法唯一匹配 ADB 端口与实例");
            }
            auto sdk = std::make_unique<NemuSession>();
            sdk->library = LoadLibraryExW((shell / "sdk" / "external_renderer_ipc.dll").c_str(),
                                         nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if (!sdk->library || !sdk->bsHAL_Nemu_Resolve("nemu_connect", sdk->connect) ||
                !sdk->bsHAL_Nemu_Resolve("nemu_disconnect", sdk->disconnect) ||
                !sdk->bsHAL_Nemu_Resolve("nemu_capture_display", sdk->capture))
                return fail("MuMu IPC SDK 加载失败或缺少导出接口");
            sdk->connection = sdk->connect(root.c_str(), instance);
            if (sdk->connection <= 0)
            {
                return fail("MuMu IPC 连接失败");
            }
            input->capture.nemu.reset(sdk.release());
        }

        auto& sdk = *input->capture.nemu;
        constexpr int32_t display = 0;
        int32_t w = 0, h = 0;
        if (sdk.capture(sdk.connection, display, 0, &w, &h, nullptr) != 0 ||
            w <= 0 || h <= 0 || w > 8192 || h > 8192)
            return fail("MuMu IPC 查询截图尺寸失败");
        const int32_t bytes = w * h * 4;
        sdk.rgba.resize(bytes);
        int32_t actual_w = w, actual_h = h;
        if (sdk.capture(sdk.connection, display, bytes, &actual_w, &actual_h, sdk.rgba.data()) != 0 ||
            actual_w != w || actual_h != h)
            return fail("MuMu IPC 截图失败或截图期间分辨率变化");

        /* src 从底行反向读取 RGBA，dst 从顶行正向写入 BGR。 */
        input->capture.bgr.resize(w * h * 3);
        for (int32_t y = 0; y < h; ++y)
        {
            const auto* src = sdk.rgba.data() + (h - 1 - y) * w * 4;
            auto* dst = input->capture.bgr.data() + y * w * 3;
            for (int32_t x = 0; x < w; ++x)
            {
                dst[3 * x]     = src[4 * x + 2];
                dst[3 * x + 1] = src[4 * x + 1];
                dst[3 * x + 2] = src[4 * x];
            }
        }
        input->capture.width = w;
        input->capture.height = h;
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Capture_Nemu" */
}   /* namespace sonette::internal */
