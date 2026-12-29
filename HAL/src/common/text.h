/*********************************************************************************
 * File     : text.h
 * Brief    : Windows 字符串转换
 * Language : CPP
 * Model    : Sonette
 * Version  : Ver0.00
 * Author   : Orchideous(feat.GPT-6.3-Astra, Qwen3-2507)
 * Date     : 26/12/29
*********************************************************************************/
#ifndef __SONETTE_HAL_COMMON_TEXT_H__
#define __SONETTE_HAL_COMMON_TEXT_H__

/*************************************include************************************/
/* Standard */
#include <string>
/* User */
/* null */

/************************************functions***********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function  : strsHAL_Text_Utf8ToWide(const std::string& text)
    * comment   : UTF-8 → UTF-16, 供Windows宽字符API使用
    * input     : text-UTF-8 文本
    * output    : 宽字符串(空输入返回空)
    ***********************************************************/
    std::wstring strsHAL_Text_Utf8ToWide(const std::string& text);
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_COMMON_TEXT_H__ */
/* end of file "text.h" */