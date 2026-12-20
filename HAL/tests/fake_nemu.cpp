// 离线模拟 MuMu 12。实例 2 返回上下倒置的 2x2 RGBA，第二次截图模拟旋转。
#include <cstring>

static int frames = 0;

extern "C" __declspec(dllexport) int nemu_connect(const wchar_t* root, int id)
{
    frames = 0;
    return root && *root && id == 2 ? 42 : 0;
}

extern "C" __declspec(dllexport) void nemu_disconnect(int) {}

extern "C" __declspec(dllexport) int nemu_capture_display(
    int connection, int display, int capacity, int* w, int* h, unsigned char* dst)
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
    const unsigned char pixels[] = {9,8,7,255, 12,11,10,255, 3,2,1,255, 6,5,4,255};
    std::memcpy(dst, pixels, sizeof(pixels));
    return 0;
}
