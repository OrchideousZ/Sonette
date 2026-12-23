#define NOMINMAX
#include <windows.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <cstdint>
#include "device.h"
#include "nemu.h"

namespace fs = std::filesystem;

struct SonetteInput::Nemu
{
    HMODULE library = nullptr;
    int32_t connection = 0;
    int32_t (*connect)(const wchar_t*, int32_t) = nullptr;
    int32_t (*capture)(int32_t, int32_t, int32_t, int32_t*, int32_t*, uint8_t*) = nullptr;
    void (*disconnect)(int32_t) = nullptr;
    std::vector<uint8_t> rgba;

    ~Nemu()
    {
        if (connection > 0)
            disconnect(connection);
        if (library)
            FreeLibrary(library);
    }

    template<class Fn>
    bool resolve(const char* name, Fn& fn)
    {
        const FARPROC proc = GetProcAddress(library, name);
        static_assert(sizeof(fn) == sizeof(proc));
        std::memcpy(&fn, &proc, sizeof(fn));
        return proc != nullptr;
    }
};

namespace
{
    // 只绑定本机实际转发到该 serial 的实例，包含旧版 7555 别名。
    int32_t FindInstance(const fs::path& root, const std::string& serial)
    {
        if (serial.rfind("127.0.0.1:", 0) != 0 && serial.rfind("localhost:", 0) != 0)
            return -1;
        const auto port = serial.substr(serial.find(':') + 1);
        if (port.empty() || port.size() > 5 || port.find_first_not_of("0123456789") != std::string::npos)
            return -1;
        const auto attr = "hostport=\"" + port + "\"";
        int32_t match = -1;
        std::error_code ec;
        for (fs::directory_iterator it(root / "vms", ec), end; !ec && it != end; it.increment(ec))
        {
            const auto name = it->path().filename().wstring();
            const std::wstring prefix = L"MuMuPlayer-12.0-";
            if (name.rfind(prefix, 0) != 0)
                continue;
            const auto id = name.substr(prefix.size());
            if (id.empty() || id.size() > 5 || id.find_first_not_of(L"0123456789") != std::wstring::npos)
                continue;
            std::ifstream config(it->path() / (name + L".nemu"));
            std::string line;
            while (std::getline(config, line))
            {
                if (line.find("<Forwarding ") != std::string::npos &&
                    line.find("guestport=\"5555\"") != std::string::npos && line.find(attr) != std::string::npos)
                {
                    if (match >= 0)
                        return -1;
                    match = std::stoi(id);
                    break;
                }
            }
        }
        return ec ? -1 : match;
    }
}

namespace sonette::internal
{
    void CloseNemu(SonetteInput* input)
    {
        delete input->nemu;
        input->nemu = nullptr;
    }

    int32_t CaptureNemu(SonetteInput* input)
    {
        auto fail = [input](const char* reason) {
            CloseNemu(input);
            return s32sHAL_Internal_Fail(input, SONETTE_ERR_IO, reason);
        };
        if (!input->nemu)
        {
            std::error_code ec;
            const auto shell = fs::absolute(input->adb_exe, ec).parent_path();
            const auto root = shell.parent_path();
            if (ec || shell.filename() != L"shell")
                return fail("MuMu IPC 需要使用安装目录下的 shell/adb.exe");
            const int32_t instance = FindInstance(root, input->serial);
            if (instance < 0)
                return fail("MuMu IPC 无法唯一匹配 ADB 端口与实例");
            auto sdk = std::make_unique<SonetteInput::Nemu>();
            sdk->library = LoadLibraryExW((shell / "sdk" / "external_renderer_ipc.dll").c_str(),
                                         nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if (!sdk->library || !sdk->resolve("nemu_connect", sdk->connect) ||
                !sdk->resolve("nemu_disconnect", sdk->disconnect) ||
                !sdk->resolve("nemu_capture_display", sdk->capture))
                return fail("MuMu IPC SDK 加载失败或缺少导出接口");
            sdk->connection = sdk->connect(root.c_str(), instance);
            if (sdk->connection <= 0)
                return fail("MuMu IPC 连接失败");
            input->nemu = sdk.release();
        }

        auto& sdk = *input->nemu;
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

        // MuMu 12 实测返回自底向上的 RGBA，统一转换成与 ADB 一致的 BGR。
        input->frame_buffer.resize(w * h * 3);
        for (int32_t y = 0; y < h; ++y)
        {
            const auto* src = sdk.rgba.data() + (h - 1 - y) * w * 4;
            auto* dst = input->frame_buffer.data() + y * w * 3;
            for (int32_t x = 0; x < w; ++x)
            {
                dst[3 * x]     = src[4 * x + 2];
                dst[3 * x + 1] = src[4 * x + 1];
                dst[3 * x + 2] = src[4 * x];
            }
        }
        input->frame_width = w;
        input->frame_height = h;
        return SONETTE_OK;
    }
}
