/*********************************************************************************
 * File:    capture_manager.cpp
 * Brief:   截图通道测速、实际帧尺寸同步与缓冲区交付
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <chrono>
#include <cstdint>
#include <cstring>
/* User */
#include "capture/capture_manager.h"
#include "capture/capture_backend.h"
#include "device/controller.h"

/********************************static functions********************************/
namespace
{
    using sonette::internal::s32sHAL_Capture_Nemu;
    using sonette::internal::s32sHAL_Capture_Png;
    using sonette::internal::s32sHAL_Capture_Raw;

    /***********************************************************
    * Function:    s32sHAL_Capture_Once(SonetteInput* input, int32_t method, int32_t* cost_ms)
    * comment:     按指定通道截一帧, 返回耗时(供 auto 选路)
    * input:       input-控制器，method-通道编号，cost_ms-耗时输出指针，可为空
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Capture_Once(SonetteInput* input, int32_t method, int32_t* cost_ms)
    {
        const auto begin = std::chrono::steady_clock::now();
        int32_t code = SONETTE_OK;
        switch (method)
        {
        case SONETTE_CAPTURE_PNG:
            code = s32sHAL_Capture_Png(input);
            break;
        case SONETTE_CAPTURE_RAW:
            code = s32sHAL_Capture_Raw(input);
            break;
        case SONETTE_CAPTURE_NEMU:
            code = s32sHAL_Capture_Nemu(input);
            break;
        default:
            return SONETTE_ERR_INVALID_ARG;
        }
        const auto end = std::chrono::steady_clock::now();
        if (cost_ms != nullptr)
        {
            *cost_ms = static_cast<int32_t>(
                std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count());
        }
        return code;
    }   /* end of function "s32sHAL_Capture_Once" */

    /***********************************************************
    * Function:    s32sHAL_Capture_SelectFastest(SonetteInput* input)
    * comment:     逐个通道实测一次, 选最快的那个(对应 MAA 的 run_simple_screenshot_benchmark)
    * input:       input-保存最快可用通道的控制器
    * output:      SONETTE_OK 或全部通道都失败的错误码
    ***********************************************************/
    int32_t s32sHAL_Capture_SelectFastest(SonetteInput* input)
    {
        int32_t best_method = 0;
        int32_t best_cost = 0;
        for (const int32_t method : { SONETTE_CAPTURE_PNG, SONETTE_CAPTURE_RAW, SONETTE_CAPTURE_NEMU })
        {
            int32_t cost = 0;
            if (s32sHAL_Capture_Once(input, method, &cost) != SONETTE_OK)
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
            return input->s32sHAL_Device_SetError(SONETTE_ERR_IO, "所有截图通道都不可用");
        }

        input->capture.active_method = best_method;
        input->capture.cost_ms = best_cost;
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Capture_SelectFastest" */
}   /* namespace */

/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function:    s32sHAL_Capture_Frame(SonetteInput* input, uint8_t* out_bgr,
    *                                           int32_t capacity, int32_t* out_width, int32_t* out_height)
    * comment:     选路 → 截一帧 → 按需拷贝给调用方
    * input:       input-已加锁的控制器，out_bgr-BGR 输出缓冲区，可为空，capacity-字节容量，out_width-帧宽输出指针，out_height-帧高输出指针
    * output:      SONETTE_OK / SONETTE_ERR_BUFFER(容量不足) / 其它错误码
    ***********************************************************/
    int32_t s32sHAL_Capture_Frame(
        SonetteInput* input, uint8_t* out_bgr, int32_t capacity, int32_t* out_width, int32_t* out_height)
    {
        /* Auto 只在第一次截图时测速选路; 选完就固定下来 */
        if (input->capture.method == SONETTE_CAPTURE_AUTO && !input->capture.resolved)
        {
            const int32_t select_code = s32sHAL_Capture_SelectFastest(input);
            if (select_code != SONETTE_OK)
            {
                return select_code;
            }
            input->capture.resolved = true;
        }
        else if (input->capture.method != SONETTE_CAPTURE_AUTO)
        {
            input->capture.active_method = input->capture.method;
        }

        /* 注意: 必须用选中的通道重新截一帧。测速过程会把 帧缓存留在最后一个
         * 被测通道的画面上, 直接拿来用会出现"选中 PNG 却返回 RAW 尺寸"的错位。 */
        int32_t cost = 0;
        const int32_t code = s32sHAL_Capture_Once(input, input->capture.active_method, &cost);
        if (code != SONETTE_OK)
        {
            return code;
        }
        input->capture.cost_ms = cost;

        /* 尺寸以帧为准。wm size 给的是物理分辨率, 游戏强制横屏时会转置(如 2160x3840 -> 3840x2160),
         * 不更新的话 tap 的坐标钳制会把 x>device_width 的点截断到屏幕左半, 点击就飞了。 */
        if (input->capture.width > 0 && input->capture.height > 0 &&
            (input->capture.width != input->device_width || input->capture.height != input->device_height))
        {
            input->device_width = input->capture.width;
            input->device_height = input->capture.height;
        }

        /* 即使容量不足，也先向调用方提供实际帧宽高，以便重新分配。 */
        if (out_width != nullptr)
        {
            *out_width = input->capture.width;
        }
        if (out_height != nullptr)
        {
            *out_height = input->capture.height;
        }

        const int32_t needed = input->capture.width * input->capture.height * 3;
        if (out_bgr != nullptr)
        {
            if (capacity < needed)
            {
                return input->s32sHAL_Device_SetError(SONETTE_ERR_BUFFER,
                    "缓冲区不足: 需要 " + std::to_string(needed) + " 字节, 实际 " +
                        std::to_string(capacity));
            }
            std::memcpy(out_bgr, input->capture.bgr.data(), static_cast<size_t>(needed));
        }

        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Capture_Frame" */
}   /* namespace sonette::internal */
