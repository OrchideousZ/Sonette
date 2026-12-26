/*********************************************************************************
 * File:    control_smoke.cpp
 * Brief:   HAL 冒烟测试 —— 用 fake_adb 顶替真机, 不需要设备
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <cstdint>

#include "interface.h"

/*
 * 校验内容:
 *   · adb 定位 / 设备选择 / 分辨率解析
 *   · 常驻 shell 的命令拼装
 *   · 设备像素坐标 / 参考坐标换算
 *   · 框内随机点(中心 60%) 与 ±jitter 抖动范围
 *   · 滑动时长倍率、端点距离下限
 * 用法: control_smoke.exe <fake_adb 的绝对路径>
 */

namespace
{
    int32_t g_failed = 0;

    /* 本测试独占一个日志文件, 并通过环境变量传给 fake_adb, 避免与服务层测试互相污染 */
    constexpr const char* kLogFile = "control_smoke.log";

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
    * Function:    log_path()
    * comment:     取本次测试的日志文件路径
    * input:       无
    * output:      日志文件路径
    ***********************************************************/
    std::string log_path()
    {
        return kLogFile;
    }

    /***********************************************************
    * Function:    read_commands()
    * comment:     读出 fake_adb 记录到的所有输入命令
    * input:       无
    * output:      命令文本列表(按写入顺序)
    ***********************************************************/
    std::vector<std::string> read_commands()
    {
        std::vector<std::string> commands;
        std::ifstream file(log_path());
        std::string line;
        const std::string prefix = "[stdin] ";
        while (std::getline(file, line))
        {
            if (line.rfind(prefix, 0) == 0)
            {
                commands.push_back(line.substr(prefix.size()));
            }
        }
        return commands;
    }

    /***********************************************************
    * Function:    parse_tap(const std::string& command, int32_t* x, int32_t* y)
    * comment:     从 "input tap X Y" 里取坐标
    * input:       命令文本, 坐标出参
    * output:      true 表示格式匹配
    ***********************************************************/
    bool parse_tap(const std::string& command, int32_t* x, int32_t* y)
    {
        return std::sscanf(command.c_str(), "input tap %d %d", x, y) == 2;
    }

    /***********************************************************
    * Function:    parse_swipe(const std::string& command, int32_t* x1, int32_t* y1, int32_t* x2, int32_t* y2, int32_t* duration)
    * comment:     从 "input swipe X Y X Y D" 里取五个数
    * input:       命令文本, 出参
    * output:      true 表示格式匹配
    ***********************************************************/
    bool parse_swipe(const std::string& command, int32_t* x1, int32_t* y1, int32_t* x2, int32_t* y2, int32_t* duration)
    {
        return std::sscanf(command.c_str(), "input swipe %d %d %d %d %d", x1, y1, x2, y2, duration) == 5;
    }

    /***********************************************************
    * Function:    in_range(int32_t value, int32_t low, int32_t high)
    * comment:     闭区间判断
    * input:       待测值, 下限, 上限
    * output:      true 表示落在 [low, high]
    ***********************************************************/
    bool in_range(int32_t value, int32_t low, int32_t high)
    {
        return value >= low && value <= high;
    }
}   /* namespace */

/***********************************************************
* Function:    main(int32_t argc, char** argv)
* comment:     冒烟测试入口: 建控制器 → 跑一遍动作 → 校验 fake_adb 记录
* input:       argv[1] = fake_adb 的路径
* output:      0 全通过 / 1 有失败 / 2 参数错误
***********************************************************/
int32_t main(int32_t argc, char** argv)
{
    if (argc < 2)
    {
        std::printf("usage: control_smoke.exe <path-to-fake_adb>\n");
        return 2;
    }
    _putenv_s("FAKE_ADB_LOG", kLogFile);
    std::remove(log_path().c_str());

    std::printf("version = %s\n", strgHAL_Device_GetSonetteVersion());

    SonetteHandle handle = pgHAL_Create_Controller("FAKE123", argv[1]);
    if (handle == nullptr)
    {
        std::printf("[ FAIL ] pgHAL_Create_Controller 返回 NULL\n");
        return 1;
    }

    const int32_t status = s32gHAL_Device_GetLastStatus(handle);
    std::printf("create  = %d (%s)\n", status, strgHAL_Device_GetLastError(handle));
    check(status == SONETTE_OK, "create 成功");
    if (status != SONETTE_OK)
    {
        vgHAL_Destroy_Controller(handle);
        return 1;
    }

    std::printf(
        "device  = %dx%d, serial = %s\n", s32gHAL_Device_GetWidth(handle), s32gHAL_Device_GetHeight(handle),
        strgHAL_Device_GetSerial(handle));
    check(s32gHAL_Device_GetWidth(handle) == 1280, "设备宽度来自 wm size");
    check(s32gHAL_Device_GetHeight(handle) == 720, "设备高度来自 wm size");
    check(std::string(strgHAL_Device_GetSerial(handle)) == "FAKE123", "序列号正确");

    /* ── 点击 ─────────────────────────────────────────────── */
    check(s32gHAL_Click_TapPoint(handle, 100, 200) == SONETTE_OK, "tap_px 返回成功");
    /* 单独验证框内采样，避免中心区域边缘的点被二次抖动移出断言范围。 */
    check(s32gHAL_Device_SetHumanize(handle, 0, 0) == SONETTE_OK, "框内采样前关闭抖动");
    check(s32gHAL_Click_TapBox(handle, 600, 300, 700, 400) == SONETTE_OK, "tap_box_px 返回成功");
    check(s32gHAL_Device_SetHumanize(handle, 1, 2) == SONETTE_OK, "恢复默认抖动");
    check(s32gHAL_Click_TapPoint_Ref(handle, 960, 540) == SONETTE_OK, "tap_ref 返回成功");
    check(s32gHAL_Click_LongPress(handle, 320, 240, 800) == SONETTE_OK, "long_press_px 返回成功");

    /* ── 滑动 ─────────────────────────────────────────────── */
    check(s32gHAL_Device_SetHumanize(handle, 0, 0) == SONETTE_OK, "关闭拟人化");
    check(s32gHAL_Swipe_Swipe(handle, 100, 600, 900, 600, 300) == SONETTE_OK, "swipe_px 返回成功");
    /* 距离 5px < min_distance(10) → 不下发 */
    check(s32gHAL_Swipe_Swipe(handle, 100, 100, 105, 100, 300) == SONETTE_OK, "过短滑动静默跳过");
    check(s32gHAL_Swipe_Swipe_Ref(handle, 200, 540, 1720, 540, 400) == SONETTE_OK, "swipe_ref 返回成功");

    check(s32gHAL_Click_TapPoint(handle, 111, 222) == SONETTE_OK, "关闭抖动后 tap_px 成功");

    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    vgHAL_Destroy_Controller(handle);

    const std::vector<std::string> commands = read_commands();
    std::printf("记录到 %zu 条输入命令:\n", commands.size());
    for (const std::string& command : commands)
    {
        std::printf("    %s\n", command.c_str());
    }
    check(commands.size() == 7, "共记录 7 条输入命令(过短滑动未下发)");

    int32_t x = 0;
    int32_t y = 0;
    int32_t x1 = 0;
    int32_t y1 = 0;
    int32_t x2 = 0;
    int32_t y2 = 0;
    int32_t duration = 0;

    if (commands.size() >= 1 && parse_tap(commands[0], &x, &y))
    {
        check(in_range(x, 98, 102) && in_range(y, 198, 202), "tap_px 落在 ±2 抖动内");
    }
    else
    {
        check(false, "tap_px 命令格式正确");
    }

    if (commands.size() >= 2 && parse_tap(commands[1], &x, &y))
    {
        check(in_range(x, 620, 680) && in_range(y, 320, 380), "tap_box_px 落在框内中心 60%");
    }
    else
    {
        check(false, "tap_box_px 命令格式正确");
    }

    if (commands.size() >= 3 && parse_tap(commands[2], &x, &y))
    {
        check(in_range(x, 638, 642) && in_range(y, 358, 362), "tap_ref 换算为设备像素 (640,360)");
    }
    else
    {
        check(false, "tap_ref 命令格式正确");
    }

    if (commands.size() >= 4 && parse_swipe(commands[3], &x1, &y1, &x2, &y2, &duration))
    {
        check(
            x1 == 320 && y1 == 240 && x2 == 320 && y2 == 240 && duration == 800,
            "long_press 用起终点相同的 swipe, 且不吃时长倍率");
    }
    else
    {
        check(false, "long_press 命令格式正确");
    }

    if (commands.size() >= 5 && parse_swipe(commands[4], &x1, &y1, &x2, &y2, &duration))
    {
        check(
            x1 == 100 && y1 == 600 && x2 == 900 && y2 == 600 && duration == 750,
            "swipe_px 时长按 2.5 倍下发(300 -> 750)");
    }
    else
    {
        check(false, "swipe_px 命令格式正确");
    }

    if (commands.size() >= 6 && parse_swipe(commands[5], &x1, &y1, &x2, &y2, &duration))
    {
        check(
            in_range(x1, 131, 135) && in_range(x2, 1145, 1149) && duration == 1000,
            "swipe_ref 换算端点(133,360)->(1147,360), 400ms -> 1000ms");
    }
    else
    {
        check(false, "swipe_ref 命令格式正确");
    }

    if (commands.size() >= 7 && parse_tap(commands[6], &x, &y))
    {
        check(x == 111 && y == 222, "关闭拟人化后坐标精确");
    }
    else
    {
        check(false, "关闭拟人化后的 tap 命令格式正确");
    }

    /* 指定设备不存在时应保留可查询的失败句柄，不能把输入发给默认设备。 */
    handle = pgHAL_Create_Controller("MISSING", argv[1]);
    check(s32gHAL_Device_GetLastStatus(handle) == SONETTE_ERR_NO_DEVICE, "拒绝不存在的序列号");
    check(s32gHAL_Click_TapPoint(handle, 1, 2) == SONETTE_ERR_STATE, "未就绪句柄拒绝输入");
    vgHAL_Destroy_Controller(handle);
    check(read_commands().size() == commands.size(), "初始化失败未发送任何输入");

    for (const char* flag : {"FAKE_SHELL_ERROR", "FAKE_SHELL_DROP", "FAKE_SHELL_TIMEOUT"})
    {
        _putenv_s(flag, "1");
        handle = pgHAL_Create_Controller("FAKE123", argv[1]);
        _putenv_s(flag, "");
        const auto before = read_commands().size();
        const int32_t expected = std::string(flag) == "FAKE_SHELL_TIMEOUT" ? SONETTE_ERR_TIMEOUT : SONETTE_ERR_IO;
        check(s32gHAL_Click_TapPoint(handle, 111, 222) == expected, flag);
        check(read_commands().size() == before + 1, "回执失败不重复发送操作");
        check(s32gHAL_Click_TapPoint(handle, 222, 333) == SONETTE_OK, "下一次操作自动重建 shell");
        vgHAL_Destroy_Controller(handle);
    }

    std::printf("\n%s (%d failed)\n", g_failed == 0 ? "ALL PASS" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
