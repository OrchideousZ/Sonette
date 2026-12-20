#include "interface.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace
{
    bool valid(const unsigned char* data, int w, int h)
    {
        return data && w > 0 && h > 0 && w <= INT32_MAX / 3 / h;
    }

    std::vector<unsigned char> luma(const unsigned char* pixels, int count)
    {
        std::vector<unsigned char> gray(count);
        for (int i = 0; i < count; ++i, pixels += 3)
            gray[i] = static_cast<unsigned char>((29 * pixels[0] + 150 * pixels[1] + 77 * pixels[2] + 128) >> 8);
        return gray;
    }
}

extern "C" SONETTE_API int u8gHAL_Vision_MatchTemplate(
    const unsigned char* image, int w, int h, const unsigned char* templ, int tw, int th,
    int* x, int* y, float* score)
{
    if (!valid(image, w, h) || !valid(templ, tw, th) || tw > w || th > h || !x || !y || !score)
        return SONETTE_ERR_INVALID_ARG;
    try
    {
        // 仅用于小范围 UI 搜索。每个位置计算去均值的归一化互相关。
        const auto src = luma(image, w * h);
        const auto pattern = luma(templ, tw * th);
        const double n = tw * th;
        int64_t sum_t = 0, sq_t = 0;
        for (int t : pattern)
        {
            sum_t += t;
            sq_t += t * t;
        }
        const double var_t = sq_t - sum_t / n * sum_t;
        if (var_t <= 0) return SONETTE_ERR_INVALID_ARG;

        *x = *y = 0;
        *score = -1;
        for (int j = 0; j <= h - th; ++j)
        {
            for (int i = 0; i <= w - tw; ++i)
            {
                int64_t sum = 0, sq = 0, dot = 0;
                for (int row = 0; row < th; ++row)
                {
                    const auto* p = src.data() + (j + row) * w + i;
                    const auto* t = pattern.data() + row * tw;
                    for (int k = 0; k < tw; ++k)
                    {
                        sum += p[k];
                        sq += p[k] * p[k];
                        dot += p[k] * t[k];
                    }
                }
                const double var = sq - sum / n * sum;
                if (var <= 0) continue;
                const double sim = (dot - sum / n * sum_t) / std::sqrt(var * var_t);
                if (sim > *score)
                {
                    *score = static_cast<float>(std::min(1.0, sim));
                    *x = i;
                    *y = j;
                }
            }
        }
        return SONETTE_OK;
    }
    catch (...)
    {
        return SONETTE_ERR_IO;
    }
}

extern "C" SONETTE_API int u8gHAL_Vision_MatchColor(
    const unsigned char* image, int w, int h, unsigned int rgb, int tolerance, float* ratio)
{
    if (!valid(image, w, h) || !ratio || rgb > 0xffffff || tolerance < 0 || tolerance > 255)
        return SONETTE_ERR_INVALID_ARG;
    const int r = rgb >> 16, g = (rgb >> 8) & 255, b = rgb & 255;
    int hits = 0;
    for (int i = 0; i < w * h; ++i, image += 3)
        if (std::abs(image[0] - b) <= tolerance && std::abs(image[1] - g) <= tolerance &&
            std::abs(image[2] - r) <= tolerance)
            ++hits;
    *ratio = static_cast<float>(hits) / (w * h);
    return SONETTE_OK;
}
