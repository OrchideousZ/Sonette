/*********************************************************************************
 * File:    text.h
 * Brief:   Windows 字符串转换
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
#ifndef SONETTE_SRC_COMMON_TEXT_H
#define SONETTE_SRC_COMMON_TEXT_H

/*************************************include************************************/
/* Standard */
#include <string>

namespace sonette::internal
{
    /***********************************************************
    * Function:    strsHAL_Text_Utf8ToWide(const std::string& text)
    * comment:     UTF-8 → UTF-16, 供 Windows 宽字符 API 使用
    * input:       text-UTF-8 文本
    * output:      宽字符串(空输入返回空)
    ***********************************************************/
    std::wstring strsHAL_Text_Utf8ToWide(const std::string& text);
}   /* namespace sonette::internal */

#endif /* SONETTE_SRC_COMMON_TEXT_H */
