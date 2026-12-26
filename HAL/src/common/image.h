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
/* Standard */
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
    * comment:     用 WIC 把 PNG 解码成 24bpp BGR
    * input:       data-输入字节指针，size-输入长度，width-宽度输出指针，height-高度输出指针，bgr-像素数组输出指针
    * output:      true 表示解码成功
    * note:        COM 若已被别的线程按其他模式初始化过(RPC_E_CHANGED_MODE), 这里直接复用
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
    * comment:     解析 screencap 原始帧头并把像素转成 24bpp BGR
    * input:       data-输入字节指针，size-输入长度，width-宽度输出指针，height-高度输出指针，bgr-像素数组输出指针
    * output:      true 表示解析成功
    * note:        头为 width, height, format，部分设备附加一个色彩空间字段
    ***********************************************************/
    bool bsHAL_Image_DecodeRawScreencap(
        const uint8_t* data,
        size_t size,
        int32_t* width,
        int32_t* height,
        std::vector<uint8_t>* bgr);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_INTERNAL_IMAGE_H__ */
