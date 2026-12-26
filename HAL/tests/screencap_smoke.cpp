/*********************************************************************************
 * File:    screencap_smoke.cpp
 * Brief:   截图冒烟测试 —— 校验多通道(PNG / Raw / Auto)与 PNG、原始帧两条解码路径
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <cstdint>

#include "sonette/hal.h"

/*
 * 用法: screencap_smoke.exe <fake_adb 路径> <测试 PNG 路径>
 *
 * fake_adb 的行为:
 *   · 带 -p  : 回放 tests/data/screencap_4x2.png(4x2, 8 个已知颜色)
 *   · 不带 -p: 现造一帧 1280x720 原始 RGBA, 图案 R=x&0xFF, G=y&0xFF, B=128, A=255
 *
 * 校验:
 *   · PNG 通道的尺寸与逐像素 BGR
 *   · Raw 通道的帧头解析、尺寸校验与逐像素 BGR
 *   · Auto 通道能选出一个可用通道, 并记录耗时
 *   · 缓冲区不足返回 SONETTE_ERR_BUFFER 且带回真实尺寸
 */

namespace
{
    int32_t g_failed = 0;

    const uint8_t kExpectedPngBgr[8][3] = {
        { 0, 0, 255 }, { 0, 255, 0 }, { 255, 0, 0 }, { 0, 255, 255 },
        { 255, 255, 0 }, { 255, 0, 255 }, { 128, 128, 128 }, { 255, 255, 255 },
    };

    /***********************************************************
    * Function:    check(bool condition, const char* what)
    * comment:     记录一条断言结果并累计失败数
    * input:       断言条件, 描述文本
    * output:      无
    ***********************************************************/
    void check(bool condition, const char* what)
    {
        std::printf("%s  %s\n", condition ? "[ PASS ]" : "[ FAIL ]", what);
        if (!condition)
        {
            ++g_failed;
        }
    }

    /***********************************************************
    * Function:    check_raw_pixel(const std::vector<uint8_t>& pixels, int32_t width, int32_t x, int32_t y)
    * comment:     校验 raw 通道某个像素是否等于 fake_adb 造的图案(转成 BGR 后)
    * input:       像素缓冲, 宽, 坐标
    * output:      true 表示匹配
    ***********************************************************/
    bool check_raw_pixel(const std::vector<uint8_t>& pixels, int32_t width, int32_t x, int32_t y)
    {
        const size_t offset = (static_cast<size_t>(y) * width + x) * 3;
        const uint8_t want_b = 128;
        const uint8_t want_g = static_cast<uint8_t>(y & 0xFF);
        const uint8_t want_r = static_cast<uint8_t>(x & 0xFF);
        const bool ok = pixels[offset + 0] == want_b && pixels[offset + 1] == want_g &&
                        pixels[offset + 2] == want_r;
        if (!ok)
        {
            std::printf(
                "    pixel(%d,%d) got B=%d G=%d R=%d, want B=%d G=%d R=%d\n", x, y, pixels[offset + 0],
                pixels[offset + 1], pixels[offset + 2], want_b, want_g, want_r);
        }
        return ok;
    }
}   /* namespace */

/***********************************************************
* Function:    main(int32_t argc, char** argv)
* comment:     建控制器 → 依次测 PNG / Raw / Auto 三条通道 → 校验像素与错误码
* input:       argv[1] fake_adb 路径, argv[2] 测试 PNG 路径
* output:      0 全通过 / 1 有失败 / 2 参数错误
***********************************************************/
int32_t main(int32_t argc, char** argv)
{
    if (argc < 3)
    {
        std::printf("usage: screencap_smoke.exe <fake_adb> <test.png>\n");
        return 2;
    }
    _putenv_s("FAKE_ADB_PNG", argv[2]);

    SonetteHandle handle = pgHAL_Create_Controller("FAKE123", argv[1]);
    if (handle == nullptr)
    {
        std::printf("[ FAIL ] pgHAL_Create_Controller 返回 NULL\n");
        return 1;
    }
    const int32_t status = s32gHAL_Device_GetLastStatus(handle);
    std::printf("create = %d (%s)\n", status, strgHAL_Device_GetLastError(handle));
    check(status == SONETTE_OK, "控制器创建成功");
    if (status != SONETTE_OK)
    {
        vgHAL_Destroy_Controller(handle);
        return 1;
    }

    int32_t width = 0;
    int32_t height = 0;

    /* ── 1) PNG 通道 ─────────────────────────────────────── */
    check(
        s32gHAL_Device_SetScreencapMethod(handle, SONETTE_CAPTURE_PNG) == SONETTE_OK, "切换到 PNG 通道");
    int32_t code = s32gHAL_Device_Screencap(handle, nullptr, 0, &width, &height);
    std::printf("png probe = %d, %dx%d\n", code, width, height);
    check(code == SONETTE_OK && width == 4 && height == 2, "PNG 通道查询尺寸得到 4x2");
    check(s32gHAL_Device_GetWidth(handle) == 4 && s32gHAL_Device_GetHeight(handle) == 2,
          "PNG 真实尺寸覆盖 wm size");

    std::vector<uint8_t> png_pixels(static_cast<size_t>(width) * height * 3, 0);
    code = s32gHAL_Device_Screencap(
        handle, png_pixels.data(), static_cast<int32_t>(png_pixels.size()), &width, &height);
    check(code == SONETTE_OK, "PNG 通道取像素成功");
    if (code == SONETTE_OK)
    {
        int32_t mismatched = 0;
        for (int32_t i = 0; i < 8; ++i)
        {
            for (int32_t channel = 0; channel < 3; ++channel)
            {
                if (png_pixels[static_cast<size_t>(i) * 3 + channel] != kExpectedPngBgr[i][channel])
                {
                    ++mismatched;
                }
            }
        }
        check(mismatched == 0, "PNG 解码后的 8 个像素 BGR 全部正确");
    }

    /* ── 2) Raw 通道 ─────────────────────────────────────── */
    check(
        s32gHAL_Device_SetScreencapMethod(handle, SONETTE_CAPTURE_RAW) == SONETTE_OK, "切换到 Raw 通道");
    std::vector<uint8_t> raw_pixels(static_cast<size_t>(1280) * 720 * 3, 0);
    code = s32gHAL_Device_Screencap(
        handle, raw_pixels.data(), static_cast<int32_t>(raw_pixels.size()), &width, &height);
    std::printf("raw       = %d, %dx%d\n", code, width, height);
    check(code == SONETTE_OK, "Raw 通道取像素成功");
    check(width == 1280 && height == 720, "Raw 通道尺寸与 wm size 一致");
    check(s32gHAL_Device_GetWidth(handle) == 1280 && s32gHAL_Device_GetHeight(handle) == 720,
          "切换到 RAW 后同步更新设备尺寸");
    if (code == SONETTE_OK)
    {
        check(
            check_raw_pixel(raw_pixels, width, 0, 0) && check_raw_pixel(raw_pixels, width, 100, 50) &&
                check_raw_pixel(raw_pixels, width, 1279, 719),
            "Raw 通道 3 个采样点 BGR 正确(RGBA→BGR 且未上下翻转)");
    }

    _putenv_s("FAKE_RAW_16", "1");
    code = s32gHAL_Device_Screencap(handle, raw_pixels.data(), static_cast<int32_t>(raw_pixels.size()), &width, &height);
    check(code == SONETTE_OK && check_raw_pixel(raw_pixels, width, 0, 0) &&
          check_raw_pixel(raw_pixels, width, 1279, 719), "16 字节 RAW 帧头首尾像素正确");
    _putenv_s("FAKE_TRUNCATE", "1");
    check(s32gHAL_Device_Screencap(handle, raw_pixels.data(), static_cast<int32_t>(raw_pixels.size()), &width, &height)
          != SONETTE_OK, "拒绝截断的 RAW 帧");
    _putenv_s("FAKE_TRUNCATE", "");
    _putenv_s("FAKE_RAW_16", "");

    /* ── 3) Auto 通道 ────────────────────────────────────── */
    check(
        s32gHAL_Device_SetScreencapMethod(handle, SONETTE_CAPTURE_AUTO) == SONETTE_OK,
        "切换到 Auto 通道");
    code = s32gHAL_Device_Screencap(
        handle, raw_pixels.data(), static_cast<int32_t>(raw_pixels.size()), &width, &height);
    const int32_t chosen = s32gHAL_Device_GetScreencapMethod(handle);
    const int32_t cost = s32gHAL_Device_GetScreencapCost(handle);
    std::printf("auto      = %d, %dx%d, 选中通道=%d, 耗时=%dms\n", code, width, height, chosen, cost);
    check(code == SONETTE_OK, "Auto 通道截图成功");
    check(chosen == SONETTE_CAPTURE_PNG || chosen == SONETTE_CAPTURE_RAW, "Auto 选中了可用通道");
    check(
        (chosen == SONETTE_CAPTURE_PNG && width == 4 && height == 2) ||
            (chosen == SONETTE_CAPTURE_RAW && width == 1280 && height == 720),
        "Auto 返回的帧尺寸与选中通道一致(没有复用测速残留帧)");
    check(cost >= 0, "记录了截图耗时");

    /* ── 4) 缓冲区不足 ───────────────────────────────────── */
    uint8_t tiny[4] = { 0, 0, 0, 0 };
    code = s32gHAL_Device_Screencap(handle, tiny, 4, &width, &height);
    std::printf("tiny      = %d, %dx%d\n", code, width, height);
    check(
        code == SONETTE_ERR_BUFFER && width > 0 && height > 0,
        "缓冲区不足返回 ERR_BUFFER 且带回真实尺寸");

    vgHAL_Destroy_Controller(handle);
    std::printf("\n%s (%d failed)\n", g_failed == 0 ? "ALL PASS" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
