/*********************************************************************************
 * File     : text.cpp
 * Brief    : 将外部UTF-8路径和设备参数转换为Windows宽字符串
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous(feat.GPT-6.3-Astra, Qwen3-2507)
 * Date     : 26/12/29
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <windows.h>
/* User */
#include "common/text.h"

/********************************static functions********************************/
/* null */


/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : strsHAL_Text_Utf8ToWide(const std::string& text)
    * comment   : UTF-8 → UTF-16, 供 Windows 宽字符 API 使用
    * input     : text-UTF-8 文本
    * output    : 宽字符串(空输入返回空)
    ***********************************************************/
    std::wstring strsHAL_Text_Utf8ToWide(const std::string& text)
    {
        /* 空输入直接返回空 */
        if (text.empty())
        {
            return {};
        }
        /* 探测所需缓冲区长度 */
        const int32_t size =
            ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int32_t>(text.size()), nullptr, 0);
        /* 转换失败/字符串为空，直接返回空 */
        if (size <= 0)
        {
            return {};
        }
        /* 转换，结果存入缓冲区wide.data */
        std::wstring wide(static_cast<size_t>(size), L'\0');
        ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int32_t>(text.size()), wide.data(), size);
        return wide;
    }   /* end of function "strsHAL_Text_Utf8ToWide" */
}   /* namespace sonette::internal */
/* end of file "text.cpp" */