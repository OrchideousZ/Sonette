// 离线模拟 MuMu 12。实例 2 返回上下倒置的 2x2 RGBA，第二次截图模拟旋转。
#include <cstring>
#include <cstdint>

static int32_t frames = 0;

extern "C" __declspec(dllexport) int32_t nemu_connect(const wchar_t* root, int32_t id)
{
    frames = 0;
    return root && *root && id == 2 ? 42 : 0;
}

extern "C" __declspec(dllexport) void nemu_disconnect(int32_t) {}

extern "C" __declspec(dllexport) int32_t nemu_capture_display(
    int32_t connection, int32_t display, int32_t capacity, int32_t* w, int32_t* h, uint8_t* dst)
{
    if (connection != 42 || display != 0) return 1;
    *w = *h = 2;
    if (!dst) return capacity == 0 ? 0 : 1;
    if (capacity != 16) return 1;
    if (++frames == 2)
    {
        *w = 3;
        return 0;
    }
    const uint8_t pixels[] = {9,8,7,255, 12,11,10,255, 3,2,1,255, 6,5,4,255};
    std::memcpy(dst, pixels, sizeof(pixels));
    return 0;
}
