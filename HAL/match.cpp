/*********************************************************************************
 * File:    match.cpp
 * Brief:   模板匹配
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
/* User */
#include "interface.h"


/********************************static functions********************************/
namespace
{
    /***********************************************************
    * Function:    bsHAL_Match_DataValidCheck(const uint8_t* data, int32_t w, int32_t h)
    * comment:     输入参数合法性校验
    * input:       data-图像指针，w-宽，h-高
    * output:      true-数据合法，false-数据不合法
    ***********************************************************/
    bool bsHAL_Match_DataValidCheck(const uint8_t* data, int32_t w, int32_t h)
    {
        /* 确保：①data不为空指针；②宽高均为正；③确保w*h*3不会溢出 */
        return ((data) && (w > 0) && (h > 0) && (w <= INT32_MAX / 3 / h));
    }   /* end of function "bsHAL_Match_DataValidCheck" */

    /***********************************************************
    * Function:    esHAL_Match_ConvertBGR2Gray(const uint8_t* pixels, int32_t count)
    * comment:     BGR转灰度
    * input:       pixels-BGR像素数据，count-像素总数
    * output:      转换后的单通道灰度数组
    ***********************************************************/
    std::vector<uint8_t> esHAL_Match_ConvertBGR2Gray(const uint8_t* pixels, int32_t count)
    {
        /* 输出的单通道灰度数组 */
        std::vector<uint8_t> gray(count);
        /* BGR转灰度 */
        for (int32_t i = 0; i < count; ++i, pixels += 3)
        {
            /* ITU-R BT.601: B-29, G-150, R-77 */
            /* (B*29 + 150*G + 77*R + 128) >> 8 */
            gray[i] = static_cast<uint8_t>((29 * pixels[0] + 150 * pixels[1] + 77 * pixels[2] + 128) >> 8);
        }
        return gray;
    }   /* end of function "esHAL_Match_ConvertBGR2Gray" */
}   /* namespace */


/********************************golbal interface********************************/
extern "C"
{
    /***********************************************************
    * Function:    s32gHAL_Match_MatchTemplate(
                        const uint8_t* image, int32_t w, int32_t h, const uint8_t* templ, int32_t tw, int32_t th,
                        int32_t* x, int32_t* y, float* score)
    * comment:     模板匹配
    * input:       image-原图，w-原图宽，h-原图高，templ-模板，tw-模板宽，th-模板高，x-匹配横坐标，y-匹配纵坐标，score-匹配分数
    * output:      SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Match_MatchTemplate(
        const uint8_t* image, int32_t w, int32_t h, const uint8_t* templ, int32_t tw, int32_t th,
        int32_t* x, int32_t* y, float* score)
    {
        /* 检查输入参数合法性：①原图和模板的指针、宽高都合法；②模板不能比原图大；③输出指针非空 */
        if ((!bsHAL_Match_DataValidCheck(image, w, h)) ||
                (!bsHAL_Match_DataValidCheck(templ, tw, th)) ||
                (tw > w || th > h) ||
                (!x || !y || !score))
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        
        /* 仅用于小范围 UI 搜索。每个位置计算去均值的归一化互相关 */
        try
        {
            /* 预处理，将BGR图像转为灰度图 */
            const auto src = esHAL_Match_ConvertBGR2Gray(image, w * h);
            const auto pattern = esHAL_Match_ConvertBGR2Gray(templ, tw * th);
            /* 模板像素总数 */
            const double dSum_Template_Pixels = tw * th;
            /* 模板所有像素灰度值之和，模板所有像素灰度值平方之和 */
            int64_t lSum_Template_Pixels_Gray = 0, lSum_Template_Pixels_Gray_Sq = 0;
            /* 模板统计 */
            for (int32_t t : pattern)
            {
                lSum_Template_Pixels_Gray += t;
                lSum_Template_Pixels_Gray_Sq += t * t;
            }
            /* 模板方差 */
            const double var_t = lSum_Template_Pixels_Gray_Sq - lSum_Template_Pixels_Gray / dSum_Template_Pixels * lSum_Template_Pixels_Gray;
            /* 如果模板为纯色，方差为0，无法计算，直接抛出invalid */
            if (var_t <= 0) return SONETTE_ERR_INVALID_ARG;

            /* 滑动窗口，在原图中搜索模板 */
            *x = *y = 0;
            *score = -1;
            for (int32_t j = 0; j <= h - th; ++j)
            {
                for (int32_t i = 0; i <= w - tw; ++i)
                {
                    int64_t sum = 0, sq = 0, dot = 0;
                    /* 计算当前所在窗口的统计量 */
                    for (int32_t row = 0; row < th; ++row)
                    {
                        const auto* p = src.data() + (j + row) * w + i;
                        const auto* t = pattern.data() + row * tw;
                        for (int32_t k = 0; k < tw; ++k)
                        {
                            sum += p[k];
                            sq += p[k] * p[k];
                            dot += p[k] * t[k];
                        }
                    }
                    /* 计算NCC相似度 */
                    const double var = sq - sum / dSum_Template_Pixels * sum;
                    if (var <= 0) continue;
                    const double sim = (dot - sum / dSum_Template_Pixels * lSum_Template_Pixels_Gray) / std::sqrt(var * var_t);
                    
                    /* 寻找最佳匹配窗口 */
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
        /* 如果内存分配失败，抛IO异常 */
        catch (...)
        {
            return SONETTE_ERR_IO;
        }
    }   /* end of function "s32gHAL_Match_MatchTemplate" */

    /***********************************************************
    * Function:    s32gHAL_Match_MatchColor(const uint8_t* image, int32_t w, int32_t h, uint32_t rgb, int32_t tolerance, float* ratio)
    * comment:     颜色匹配检查
    * input:       image-搜索区域，w-搜索区域宽，h-搜索区域高，rgb-目标颜色，tolerance-颜色容差，ratio-匹配像素占比
    * output:      SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Match_MatchColor(
        const uint8_t* image, int32_t w, int32_t h, uint32_t rgb, int32_t tolerance, float* ratio)
    {
        /* 检查输入参数合法性：①图像指针、宽高合法；②ratio输出指针非空；③rgb不超过24位；④tolerance在[0, 255]范围内 */
        if ((!bsHAL_Match_DataValidCheck(image, w, h)) ||
                (!ratio) ||
                (rgb > 0xffffff) ||
                (tolerance < 0 || tolerance > 255))
        {
            return SONETTE_ERR_INVALID_ARG;
        }

        /* 拆解目标颜色RGB分量 */
        const int32_t r = rgb >> 16, g = (rgb >> 8) & 255, b = rgb & 255;

        /* 逐像素检查 */
        int32_t hits = 0;
        for (int32_t i = 0; i < w * h; ++i, image += 3)
        {
            if ((std::abs(image[0] - b) <= tolerance && std::abs(image[1] - g) <= tolerance) &&
                (std::abs(image[2] - r) <= tolerance))
            {
                ++hits;
            }
        }

        /* 返回值-匹配像素占比 */
        *ratio = static_cast<float>(hits) / (w * h);
        return SONETTE_OK;
    }   /* end of function "s32gHAL_Match_MatchColor" */
}   /* extern "C" */
