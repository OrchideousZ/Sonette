/*********************************************************************************
 * File:    preprocess.cpp
 * Brief:   LetterBox 等比缩放与补边、BGR 转 RGB 与输入量化
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
/* User */
#include "vision/vision.h"

/********************************static functions********************************/
namespace
{
    /***********************************************************
    * Function:    s8sHAL_Vision_Quantize(float value, float scale, int32_t zero)
    * comment:     把 [0,1] 的 float 量化成 int8
    * input:       value-原始值，scale-量化步长，zero-零点
    * output:      int8 量化值
    ***********************************************************/
    int8_t s8sHAL_Vision_Quantize(float value, float scale, int32_t zero)
    {
        const int32_t quantized =
            static_cast<int32_t>(std::lround((std::min)(value / scale, 255.0f))) + zero;
        if (quantized < -128)
        {
            return static_cast<int8_t>(-128);
        }
        if (quantized > 127)
        {
            return static_cast<int8_t>(127);
        }
        return static_cast<int8_t>(quantized);
    }   /* end of function "s8sHAL_Vision_Quantize" */
}   /* namespace */

/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function:    esHAL_Vision_FillInput(SonetteVision* vision, const uint8_t* bgr,
    *                                     int32_t width, int32_t height)
    * comment:     将 BGR 原帧等比缩放并居中补灰边，转 RGB 后写入模型张量
    * input:       vision-视觉句柄，bgr-原图指针，width-原图宽度，height-原图高度
    * output:      当前帧的补边偏移和从有效区域映回原图的比例
    ***********************************************************/
    LetterBoxTransform esHAL_Vision_FillInput(
        SonetteVision* vision, const uint8_t* bgr, int32_t width, int32_t height)
    {
        const TfLiteTensor* tensor = vision->api.InterpreterGetInputTensor(vision->interpreter, 0);
        void* tensor_data = vision->api.TensorData(tensor);

        const int32_t out_w = vision->input_width;
        const int32_t out_h = vision->input_height;
        /* 先取整有效区域，奇数余量多出的一像素留在右侧或下侧。 */
        const double gain = (std::min)(static_cast<double>(out_w) / width,
                                        static_cast<double>(out_h) / height);
        const int32_t resized_w = (std::max)(1, static_cast<int32_t>(std::lround(width * gain)));
        const int32_t resized_h = (std::max)(1, static_cast<int32_t>(std::lround(height * gain)));
        const int32_t left = (out_w - resized_w) / 2;
        const int32_t top_pad = (out_h - resized_h) / 2;
        const float scale_x = static_cast<float>(width) / resized_w;
        const float scale_y = static_cast<float>(height) / resized_h;
        const int32_t src_stride = width * 3;

        auto* out_int8 = static_cast<int8_t*>(tensor_data);
        auto* out_float = static_cast<float*>(tensor_data);
        /* 直接写入张量，灰边与图像使用相同的归一化和量化参数。 */
        if (resized_w != out_w || resized_h != out_h)
        {
            constexpr float gray = 114.0f / 255.0f;
            const size_t elements = static_cast<size_t>(out_w) * out_h * 3;
            if (vision->input_int8)
            {
                std::fill_n(out_int8, elements,
                            s8sHAL_Vision_Quantize(gray, vision->input_scale, vision->input_zero));
            }
            else
            {
                std::fill_n(out_float, elements, gray);
            }
        }

        for (int32_t dy = 0; dy < resized_h; ++dy)
        {
            float fy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
            if (fy < 0.0f)
            {
                fy = 0.0f;
            }
            const int32_t y0 = static_cast<int32_t>(fy);
            const int32_t y1 = (y0 + 1 < height) ? y0 + 1 : y0;
            const float wy = fy - static_cast<float>(y0);

            for (int32_t dx = 0; dx < resized_w; ++dx)
            {
                float fx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
                if (fx < 0.0f)
                {
                    fx = 0.0f;
                }
                const int32_t x0 = static_cast<int32_t>(fx);
                const int32_t x1 = (x0 + 1 < width) ? x0 + 1 : x0;
                const float wx = fx - static_cast<float>(x0);

                const uint8_t* p00 = bgr + static_cast<size_t>(y0) * src_stride + x0 * 3;
                const uint8_t* p01 = bgr + static_cast<size_t>(y0) * src_stride + x1 * 3;
                const uint8_t* p10 = bgr + static_cast<size_t>(y1) * src_stride + x0 * 3;
                const uint8_t* p11 = bgr + static_cast<size_t>(y1) * src_stride + x1 * 3;

                const size_t dst = (static_cast<size_t>(dy + top_pad) * out_w + left + dx) * 3;
                for (int32_t channel = 0; channel < 3; ++channel)
                {
                    /* BGR -> RGB: 目标第 0 通道取原图 R(下标 2) */
                    const int32_t source_channel = 2 - channel;
                    const float top =
                        (1.0f - wx) * p00[source_channel] + wx * p01[source_channel];
                    const float bottom =
                        (1.0f - wx) * p10[source_channel] + wx * p11[source_channel];
                    const float value = ((1.0f - wy) * top + wy * bottom) / 255.0f;

                    if (vision->input_int8)
                    {
                        out_int8[dst + channel] =
                            s8sHAL_Vision_Quantize(value, vision->input_scale, vision->input_zero);
                    }
                    else
                    {
                        out_float[dst + channel] = value;
                    }
                }
            }
        }
        return { left, top_pad, scale_x, scale_y };
    }   /* end of function "esHAL_Vision_FillInput" */
}   /* namespace sonette::internal */
