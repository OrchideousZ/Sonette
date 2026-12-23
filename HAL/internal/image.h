/*********************************************************************************
 * File:    image.h
 * Brief:   HAL 内部头 —— 图像编解码(不依赖第三方图像库)
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
#ifndef __SONETTE_HAL_INTERNAL_IMAGE_H__
#define __SONETTE_HAL_INTERNAL_IMAGE_H__

/*************************************include************************************/
#include <cstddef>
#include <vector>
#include <cstdint>

/*
 * 为什么用 WIC 而不是 OpenCV / stb_image
 *   · OpenCV 是重型依赖(数十 MB), 与"HAL 低开销、编译一次长期不更新"冲突;
 *   · stb_image 要往仓库里塞 7k 行第三方头文件;
 *   · WIC 是 Windows 自带组件(Vista 起), 直接给 24bppBGR, 零第三方依赖,
 *     也顺手支持未来可能的 JPEG/BMP。
 * 代价: 链接需要 ole32 + windowscodecs, 且只能在 Windows 上跑(与整个 HAL 一致)。
 */

namespace sonette::internal
{
    /***********************************************************
    * Function:    bsHAL_Image_DecodePng(const uint8_t* data, size_t size,
    *                                   int32_t* width, int32_t* height,
    *                                   std::vector<uint8_t>* bgr)
    * comment:     PNG 内存流 → 24bpp BGR, 行紧密排列(stride = width * 3)
    * input:       data图像字节, size字节数, width/height尺寸出参, bgr像素出参
    * output:      true 表示解码成功
    ***********************************************************/
    bool bsHAL_Image_DecodePng(
        const uint8_t* data,
        size_t size,
        int32_t* width,
        int32_t* height,
        std::vector<uint8_t>* bgr);

    /***********************************************************
    * Function:    bsHAL_Image_DecodeRawScreencap(const uint8_t* data, size_t size,
    *                                            int32_t* width, int32_t* height,
    *                                            std::vector<uint8_t>* bgr)
    * comment:     `screencap`(不带 -p) 的原始帧: 12 或 16 字节头 [w,h,format,可选色彩空间] + 像素, 转成 24bpp BGR
    * input:       data原始字节, size长度, width/height尺寸出参, bgr像素出参
    * output:      true 表示解析成功
    * note:        支持的 format: 1=RGBA_8888, 2=RGBX_8888, 3=RGB_888, 4=RGB_565
    ***********************************************************/
    bool bsHAL_Image_DecodeRawScreencap(
        const uint8_t* data,
        size_t size,
        int32_t* width,
        int32_t* height,
        std::vector<uint8_t>* bgr);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_INTERNAL_IMAGE_H__ */
