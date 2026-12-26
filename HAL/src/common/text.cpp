/*********************************************************************************
 * File:    text.cpp
 * Brief:   将外部 UTF-8 路径和设备参数转换为 Windows 宽字符串
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <windows.h>
/* User */
#include "common/text.h"

/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function:    strsHAL_Text_Utf8ToWide(const std::string& text)
    * comment:     UTF-8 → UTF-16, 供 Windows 宽字符 API 使用
    * input:       text-UTF-8 文本
    * output:      宽字符串(空输入返回空)
    ***********************************************************/
    std::wstring strsHAL_Text_Utf8ToWide(const std::string& text)
    {
        if (text.empty())
        {
            return {};
        }
        const int32_t size =
            ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int32_t>(text.size()), nullptr, 0);
        if (size <= 0)
        {
            return {};
        }
        std::wstring wide(static_cast<size_t>(size), L'\0');
        ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int32_t>(text.size()), wide.data(), size);
        return wide;
    }   /* end of function "strsHAL_Text_Utf8ToWide" */
}   /* namespace sonette::internal */
