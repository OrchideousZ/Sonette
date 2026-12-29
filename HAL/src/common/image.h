/*********************************************************************************
 * File     : image.h
 * Brief    : HAL 内部头 —— 图像编解码(不依赖第三方图像库)
 * Language : CPP
 * Model    : Sonette
 * Version  : Ver0.00
 * Author   : Orchideous
 * Date     : 26/12/29
*********************************************************************************/
#ifndef __SONETTE_HAL_COMMON_IMAGE_H__
#define __SONETTE_HAL_COMMON_IMAGE_H__

/*************************************include************************************/
/* Standard */
#include <cstddef>
#include <vector>
#include <cstdint>


/************************************functions***********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : bsHAL_Image_DecodePng(const uint8_t* data, size_t size,
    *                                   int32_t* width, int32_t* height,
    *                                   std::vector<uint8_t>* bgr)
    * comment   : 用 WIC 把 PNG 解码成 24bpp BGR
    * input     : data-输入字节指针，size-输入长度，width-宽度输出指针，height-高度输出指针，bgr-像素数组输出指针
    * output    : true 表示解码成功
    ***********************************************************/
    bool bsHAL_Image_DecodePng(
        const uint8_t* data,
        size_t size,
        int32_t* width,
        int32_t* height,
        std::vector<uint8_t>* bgr);

    /***********************************************************
    * Function  : bsHAL_Image_DecodeRawScreencap(const uint8_t* data, size_t size,
    *                                            int32_t* width, int32_t* height,
    *                                            std::vector<uint8_t>* bgr)
    * comment   : 解析 screencap 原始帧头并把像素转成 24bpp BGR
    * input     : data-输入字节指针，size-输入长度，width-宽度输出指针，height-高度输出指针，bgr-像素数组输出指针
    * output    : true 表示解析成功
    ***********************************************************/
    bool bsHAL_Image_DecodeRawScreencap(
        const uint8_t* data,
        size_t size,
        int32_t* width,
        int32_t* height,
        std::vector<uint8_t>* bgr);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_COMMON_IMAGE_H__ */
/* end of file "image.h" */