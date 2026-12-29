/*********************************************************************************
 * File     : nemu_ipc.cpp
 * Brief    : MuMu实例匹配、IPC生命周期与像素转换
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous(feat.GPT-6.3-Astra, Qwen3-2507)
 * Date     : 26/12/29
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
    * Function  : s32sHAL_Nemu_FindInstance(const fs::path& root, const std::string& serial)
    * comment   : 根据ADB序列号找到MuMu的实例编号
    * input     : root-安装目录，serial-设备序列号
    * output    : 实例编号，无法唯一匹配时返回 -1
    ***********************************************************/
    int32_t s32sHAL_Nemu_FindInstance(const fs::path& root, const std::string& serial)
    {
        /* 验证并提取端口号 */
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
        /* 异常码 */
        std::error_code ec;
        /* 遍历vms目录 */
        for (fs::directory_iterator it(root / "vms", ec), end; !ec && it != end; it.increment(ec))
        {
            const auto name = it->path().filename().wstring();
            const std::wstring prefix = L"MuMuPlayer-12.0-";
            if (name.rfind(prefix, 0) != 0)
            {
                continue;
            }
            const auto id = name.substr(prefix.size());
            /* 提取实例ID */
            if (id.empty() || id.size() > 5 || id.find_first_not_of(L"0123456789") != std::wstring::npos)
            {
                continue;
            }

            /* 读取.nemu配置文件 */
            std::ifstream config(it->path() / (name + L".nemu"));
            std::string line;
            while (std::getline(config, line))
            {
                if (line.find("<Forwarding ") != std::string::npos &&
                    line.find("guestport=\"5555\"") != std::string::npos && line.find(attr) != std::string::npos)
                {
                    /* 匹配到另一个实例，match当前有值，歧义 */
                    if (match >= 0)
                    {
                        return -1;
                    }
                    /* 记录实例ID */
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
        /* SDK DLL句柄 */
        HMODULE library = nullptr;
        /* IPC连接ID */
        int32_t connection = 0;
        /* 连接函数 */
        int32_t (*connect)(const wchar_t*, int32_t) = nullptr;
        /* 截图函数 */
        int32_t (*capture)(int32_t, int32_t, int32_t, int32_t*, int32_t*, uint8_t*) = nullptr;
        /* 断开连接 */
        void (*disconnect)(int32_t) = nullptr;
        /* 帧缓存 */
        std::vector<uint8_t> rgba;

        /***********************************************************
        * Function  : ~NemuSession()
        * comment   : 析构函数，断开有效连接后卸载SDK
        * input     : null
        * output    : null
        ***********************************************************/
        ~NemuSession()
        {
            if (connection > 0)
            {
                /* 断开连接 */
                disconnect(connection);
            }
            if (library)
            {
                /* 检查library非空后卸载SDK */
                FreeLibrary(library);
            }
        }   /* end of function "~NemuSession" */

        /***********************************************************
        * Function  : bsHAL_Nemu_Resolve(const char* name, Fn& fn)
        * comment   : 解析 SDK 函数地址
        * input     : name-导出名称指针，fn-写回对应类型的函数指针
        * output    : 成功时返回 true
        ***********************************************************/
        template<class Fn>
        bool bsHAL_Nemu_Resolve(const char* name, Fn& fn)
        {
            /* 获取函数地址 */
            const FARPROC proc = GetProcAddress(library, name);
            /* 编译期检查函数指针大小匹配 */
            static_assert(sizeof(fn) == sizeof(proc));
            /* 把FARPROC复制到实际函数指针类型 */
            std::memcpy(&fn, &proc, sizeof(fn));
            return proc != nullptr;
        }   /* end of function "bsHAL_Nemu_Resolve" */
    };

    /***********************************************************
    * Function  : vsHAL_Nemu_Destroy(NemuSession* session)
    * comment   : 断开IPC并释放SDK
    * input     : session-独占会话指针
    * output    : null
    ***********************************************************/
    void vsHAL_Nemu_Destroy(NemuSession* session)
    {
        delete session;
    }   /* end of function "vsHAL_Nemu_Destroy" */

    /***********************************************************
    * Function  : s32sHAL_Capture_Nemu(SonetteInput* input)
    * comment   : 通过MuMu IPC截图并翻转为顶向下的BGR
    * input     : input-持有会话、帧缓存和尺寸的控制器
    * output    : SONETTE_OK 或 SONETTE_ERR_IO
    ***********************************************************/
    int32_t s32sHAL_Capture_Nemu(SonetteInput* input)
    {
        /* 捕获input指针；重置nemu会话；设置错误状态并返回错误码 */
        auto fail = [input](const char* reason) {
            input->capture.nemu.reset();
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, reason);
        };
        if (!input->capture.nemu)
        {
            /* 第一次截图时初始化 */
            std::error_code ec;
            const auto shell = fs::absolute(input->adb.exe, ec).parent_path();
            const auto root = shell.parent_path();
            if (ec || shell.filename() != L"shell")
            {
                return fail("MuMu IPC需要使用安装目录下的shell/adb.exe");
            }
            const int32_t instance = s32sHAL_Nemu_FindInstance(root, input->adb.serial);
            if (instance < 0)
            {
                return fail("MuMu IPC无法唯一匹配ADB端口与实例");
            }
            auto sdk = std::make_unique<NemuSession>();

            /* 加载DLL并解析函数 */
            sdk->library = LoadLibraryExW((shell / "sdk" / "external_renderer_ipc.dll").c_str(),
                                         nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if (!sdk->library || !sdk->bsHAL_Nemu_Resolve("nemu_connect", sdk->connect) ||
                !sdk->bsHAL_Nemu_Resolve("nemu_disconnect", sdk->disconnect) ||
                !sdk->bsHAL_Nemu_Resolve("nemu_capture_display", sdk->capture))
            {
                return fail("MuMu IPC SDK加载失败或缺少导出接口");
            }
            /* 建立IPC连接 */
            sdk->connection = sdk->connect(root.c_str(), instance);
            if (sdk->connection <= 0)
            {
                return fail("MuMu IPC连接失败");
            }
            /* 释放SDK所有权 */
            input->capture.nemu.reset(sdk.release());
        }

        auto& sdk = *input->capture.nemu;
        constexpr int32_t display = 0;
        int32_t w = 0, h = 0;
        /* 查询尺寸 */
        if (sdk.capture(sdk.connection, display, 0, &w, &h, nullptr) != 0 ||
            w <= 0 || h <= 0 || w > 8192 || h > 8192)
        {
            return fail("MuMu IPC 查询截图尺寸失败");
        }

        /* 分配buffer */
        const int32_t bytes = w * h * 4;
        sdk.rgba.resize(bytes);

        /* 截图 */
        int32_t actual_w = w, actual_h = h;
        if (sdk.capture(sdk.connection, display, bytes, &actual_w, &actual_h, sdk.rgba.data()) != 0 ||
            actual_w != w || actual_h != h)
        {
            return fail("MuMu IPC 截图失败或截图期间分辨率变化");
        }

        /* MUMU SDK返回的帧是上下反转的，需要将帧进行上下翻转；将RGBA转换成BGR供脚本处理 */
        input->capture.bgr.resize(w * h * 3);
        for (int32_t y = 0; y < h; ++y)
        {
            /* MUMU截取的RGBA数据 */
            const auto* src = sdk.rgba.data() + (h - 1 - y) * w * 4;
            /* 目标的BGR数据 */
            auto* dst = input->capture.bgr.data() + y * w * 3;
            /* 帧像素处理 */
            for (int32_t x = 0; x < w; ++x)
            {
                /* 丢弃A通道，交换R和B */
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
/* end of file "nemu_ipc.cpp" */