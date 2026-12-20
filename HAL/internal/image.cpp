/*********************************************************************************
 * File:    image.cpp
 * Brief:   HAL 内部实现 —— PNG 解码(WIC)
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
#include <cstring>
#include <vector>

#if !defined(_WIN32)
#  error "HAL: 图像模块当前仅实现 Windows 后端"
#endif

#ifndef NOMINMAX
#  define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <objbase.h>
#include <wincodec.h>

#include "image.h"

namespace
{
    /***********************************************************
    * Function:    bsHAL_Image_CreateStream(const unsigned char* data, size_t size, IStream** out)
    * comment:     把内存字节包成一个 COM IStream, 供 WIC 解码器读取
    * input:       data字节, size长度, out流对象出参
    * output:      true 表示创建成功
    ***********************************************************/
    bool bsHAL_Image_CreateStream(const unsigned char* data, size_t size, IStream** out)
    {
        HGLOBAL memory = ::GlobalAlloc(GMEM_MOVEABLE, size);
        if (memory == nullptr)
        {
            return false;
        }

        void* target = ::GlobalLock(memory);
        if (target == nullptr)
        {
            ::GlobalFree(memory);
            return false;
        }
        std::memcpy(target, data, size);
        ::GlobalUnlock(memory);

        /* 第二个参数 TRUE 表示流对象负责释放这块内存 */
        return SUCCEEDED(::CreateStreamOnHGlobal(memory, TRUE, out));
    }
}   /* namespace */

namespace sonette::internal
{
    /***********************************************************
    * Function:    bsHAL_Image_DecodePng(const unsigned char* data, size_t size,
    *                                   int* width, int* height,
    *                                   std::vector<unsigned char>* bgr)
    * comment:     用 WIC 把 PNG 解码成 24bpp BGR
    * input:       data图像字节, size字节数, width/height尺寸出参, bgr像素出参
    * output:      true 表示解码成功
    * note:        COM 若已被别的线程按其他模式初始化过(RPC_E_CHANGED_MODE), 这里直接复用
    ***********************************************************/
    bool bsHAL_Image_DecodePng(
        const unsigned char* data,
        size_t size,
        int* width,
        int* height,
        std::vector<unsigned char>* bgr)
    {
        if (data == nullptr || size == 0 || width == nullptr || height == nullptr || bgr == nullptr)
        {
            return false;
        }

        const HRESULT com_result = ::CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        const bool com_owned = SUCCEEDED(com_result);
        if (!com_owned && com_result != RPC_E_CHANGED_MODE)
        {
            return false;
        }

        IWICImagingFactory* factory = nullptr;
        IStream* stream = nullptr;
        IWICBitmapDecoder* decoder = nullptr;
        IWICBitmapFrameDecode* frame = nullptr;
        IWICFormatConverter* converter = nullptr;
        bool ok = false;

        do
        {
            if (FAILED(::CoCreateInstance(
                    CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory))))
            {
                break;
            }

            if (!bsHAL_Image_CreateStream(data, size, &stream))
            {
                break;
            }

            if (FAILED(factory->CreateDecoderFromStream(
                    stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder)))
            {
                break;
            }

            if (FAILED(decoder->GetFrame(0, &frame)))
            {
                break;
            }

            UINT image_width = 0;
            UINT image_height = 0;
            if (FAILED(frame->GetSize(&image_width, &image_height)) || image_width == 0 || image_height == 0)
            {
                break;
            }

            if (FAILED(factory->CreateFormatConverter(&converter)))
            {
                break;
            }
            if (FAILED(converter->Initialize(
                    frame, GUID_WICPixelFormat24bppBGR, WICBitmapDitherTypeNone, nullptr, 0.0,
                    WICBitmapPaletteTypeCustom)))
            {
                break;
            }

            const UINT stride = image_width * 3;
            bgr->resize(static_cast<size_t>(stride) * image_height);
            if (FAILED(converter->CopyPixels(
                    nullptr, stride, static_cast<UINT>(bgr->size()), bgr->data())))
            {
                bgr->clear();
                break;
            }

            *width = static_cast<int>(image_width);
            *height = static_cast<int>(image_height);
            ok = true;
        } while (false);

        if (converter != nullptr)
        {
            converter->Release();
        }
        if (frame != nullptr)
        {
            frame->Release();
        }
        if (decoder != nullptr)
        {
            decoder->Release();
        }
        if (stream != nullptr)
        {
            stream->Release();
        }
        if (factory != nullptr)
        {
            factory->Release();
        }
        if (com_owned)
        {
            ::CoUninitialize();
        }
        return ok;
    }

    /***********************************************************
    * Function:    u32sHAL_Image_ReadU32(const unsigned char* p)
    * comment:     小端读 32 位(Android screencap 头是小端)
    * input:       4 字节指针
    * output:      读出的值
    ***********************************************************/
    static unsigned int u32sHAL_Image_ReadU32(const unsigned char* p)
    {
        return static_cast<unsigned int>(p[0]) | (static_cast<unsigned int>(p[1]) << 8) |
               (static_cast<unsigned int>(p[2]) << 16) | (static_cast<unsigned int>(p[3]) << 24);
    }

    /***********************************************************
    * Function:    bsHAL_Image_DecodeRawScreencap(const unsigned char* data, size_t size,
    *                                            int* width, int* height,
    *                                            std::vector<unsigned char>* bgr)
    * comment:     解析 screencap 原始帧头并把像素转成 24bpp BGR
    * input:       data原始字节, size长度, width/height尺寸出参, bgr像素出参
    * output:      true 表示解析成功
    * note:        头为 width, height, format，部分设备附加一个色彩空间字段
    ***********************************************************/
    bool bsHAL_Image_DecodeRawScreencap(
        const unsigned char* data,
        size_t size,
        int* width,
        int* height,
        std::vector<unsigned char>* bgr)
    {
        constexpr size_t min_header_size = 12;
        if (data == nullptr || size < min_header_size || width == nullptr || height == nullptr || bgr == nullptr)
        {
            return false;
        }

        const unsigned int raw_width = u32sHAL_Image_ReadU32(data + 0);
        const unsigned int raw_height = u32sHAL_Image_ReadU32(data + 4);
        const unsigned int format = u32sHAL_Image_ReadU32(data + 8);
        if (raw_width == 0 || raw_height == 0 || raw_width > 8192 || raw_height > 8192)
        {
            return false;
        }

        size_t bytes_per_pixel = 0;
        switch (format)
        {
        case 1: /* RGBA_8888 */
        case 2: /* RGBX_8888 */
            bytes_per_pixel = 4;
            break;
        case 3: /* RGB_888 */
            bytes_per_pixel = 3;
            break;
        case 4: /* RGB_565 */
            bytes_per_pixel = 2;
            break;
        default:
            return false; /* 未知格式: 宁可失败, 也不要让 benchmark 选中一个乱七八糟的通道 */
        }

        const size_t pixel_count = static_cast<size_t>(raw_width) * raw_height;
        const size_t payload = pixel_count * bytes_per_pixel;
        if (size != payload + 12 && size != payload + 16)
        {
            return false;
        }

        bgr->resize(pixel_count * 3);
        const unsigned char* src = data + (size - payload);
        unsigned char* dst = bgr->data();

        for (size_t i = 0; i < pixel_count; ++i)
        {
            if (bytes_per_pixel >= 3)
            {
                /* 内存里是 R,G,B,(A|X) */
                dst[i * 3 + 0] = src[i * bytes_per_pixel + 2];
                dst[i * 3 + 1] = src[i * bytes_per_pixel + 1];
                dst[i * 3 + 2] = src[i * bytes_per_pixel + 0];
            }
            else
            {
                const unsigned short packed =
                    static_cast<unsigned short>(src[i * 2]) |
                    static_cast<unsigned short>(static_cast<unsigned short>(src[i * 2 + 1]) << 8);
                const unsigned int r5 = (packed >> 11) & 0x1F;
                const unsigned int g6 = (packed >> 5) & 0x3F;
                const unsigned int b5 = packed & 0x1F;
                dst[i * 3 + 0] = static_cast<unsigned char>((b5 * 255) / 31);
                dst[i * 3 + 1] = static_cast<unsigned char>((g6 * 255) / 63);
                dst[i * 3 + 2] = static_cast<unsigned char>((r5 * 255) / 31);
            }
        }

        *width = static_cast<int>(raw_width);
        *height = static_cast<int>(raw_height);
        return true;
    }
}   /* namespace sonette::internal */
