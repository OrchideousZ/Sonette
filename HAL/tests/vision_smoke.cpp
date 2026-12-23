/*********************************************************************************
 * File:    vision_smoke.cpp
 * Brief:   视觉模块冒烟测试 —— 真实加载 TFLite 模型并跑一帧推理
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
#include <cstdio>
#include <string>
#include <vector>
#include <cstdint>

#include "interface.h"

/*
 * 用法: vision_smoke.exe <model.tflite> <labels.txt>
 * 依赖: tensorflowlite_c.dll 与可执行文件同目录(或 PATH 中)
 *
 * 校验内容:
 *   · TFLite 动态加载与函数解析
 *   · 标签文件读取
 *   · 模型输入尺寸/类型从张量读取
 *   · 任意分辨率输入 → 内部缩放 → 推理 → 解析
 */

namespace
{
    int32_t g_failed = 0;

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
}   /* namespace */

/***********************************************************
* Function:    main(int32_t argc, char** argv)
* comment:     建视觉句柄 → 造一帧 1280x720 测试图 → 推理 → 校验结果
* input:       argv[1] 模型路径, argv[2] 标签文件路径
* output:      0 全通过 / 1 有失败 / 2 参数错误
***********************************************************/
int32_t main(int32_t argc, char** argv)
{
    if (argc < 3)
    {
        std::printf("usage: vision_smoke.exe <model.tflite> <labels.txt>\n");
        return 2;
    }

    SonetteVisionHandle vision = pgHAL_Create_Vision(argv[1], argv[2]);
    if (vision == nullptr)
    {
        std::printf("[ FAIL ] pgHAL_Create_Vision 返回 NULL\n");
        return 1;
    }

    const int32_t status = s32gHAL_Vision_GetLastStatus(vision);
    std::printf("create = %d (%s)\n", status, strgHAL_Vision_GetLastError(vision));
    check(status == SONETTE_OK, "模型加载成功");
    if (status != SONETTE_OK)
    {
        vgHAL_Destroy_Vision(vision);
        return 1;
    }

    const int32_t input_w = s32gHAL_Vision_GetInputWidth(vision);
    const int32_t input_h = s32gHAL_Vision_GetInputHeight(vision);
    const int32_t label_count = s32gHAL_Vision_GetLabelCount(vision);
    std::printf("input = %dx%d, labels = %d, label[0] = %s\n", input_w, input_h, label_count,
                strgHAL_Vision_GetLabel(vision, 0));
    check(input_w > 0 && input_h > 0, "输入尺寸来自张量");
    check(label_count == 68, "标签数为 68(与模型的 72-4 个类别一致)");

    /* 造一帧 1280x720 的 BGR 图: 灰底 + 中间一块白矩形, 让模型至少能看到东西 */
    const int32_t frame_w = 1280;
    const int32_t frame_h = 720;
    std::vector<uint8_t> frame(static_cast<size_t>(frame_w) * frame_h * 3, 96);
    for (int32_t y = 200; y < 400; ++y)
    {
        for (int32_t x = 500; x < 780; ++x)
        {
            const size_t index = (static_cast<size_t>(y) * frame_w + x) * 3;
            frame[index + 0] = 240;
            frame[index + 1] = 240;
            frame[index + 2] = 240;
        }
    }

    const int32_t max_boxes = 50;
    std::vector<float> boxes(static_cast<size_t>(max_boxes) * 6, 0.0f);
    int32_t count = -1;
    const int32_t detect_status =
        s32gHAL_Vision_Detect(vision, frame.data(), frame_w, frame_h, boxes.data(), max_boxes, &count);
    std::printf("detect = %d, boxes = %d\n", detect_status, count);
    check(detect_status == SONETTE_OK, "推理返回成功");
    check(count >= 0 && count <= max_boxes, "框数在合法范围");

    for (int32_t i = 0; i < count && i < 5; ++i)
    {
        std::printf(
            "    [%d] %-28s x1=%.1f y1=%.1f x2=%.1f y2=%.1f conf=%.3f\n", i,
            strgHAL_Vision_GetLabel(vision, static_cast<int32_t>(boxes[i * 6 + 5])), boxes[i * 6 + 0],
            boxes[i * 6 + 1], boxes[i * 6 + 2], boxes[i * 6 + 3], boxes[i * 6 + 4]);
    }

    check(s32gHAL_Vision_SetThreshold(vision, 0.9f, 0.45f) == SONETTE_OK, "阈值设置成功");
    const int32_t empty_status =
        s32gHAL_Vision_Detect(vision, frame.data(), frame_w, frame_h, boxes.data(), max_boxes, &count);
    std::printf("高阈值 detect = %d, boxes = %d\n", empty_status, count);
    check(empty_status == SONETTE_OK && count == 0, "阈值 0.9 时该测试图不应有框");

    check(
        s32gHAL_Vision_Detect(vision, nullptr, frame_w, frame_h, boxes.data(), max_boxes, &count) ==
            SONETTE_ERR_INVALID_ARG,
        "空图像指针返回参数错误");

    vgHAL_Destroy_Vision(vision);
    vision = pgHAL_Create_Vision(argv[1], SINGLE_LABEL_FILE);
    check(vision && s32gHAL_Vision_GetLastStatus(vision) != SONETTE_OK &&
          std::string(strgHAL_Vision_GetLastError(vision)).find("类别数") != std::string::npos,
          "加载时拒绝与模型不匹配的标签数量");
    vgHAL_Destroy_Vision(vision);
    std::printf("\n%s (%d failed)\n", g_failed == 0 ? "ALL PASS" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
