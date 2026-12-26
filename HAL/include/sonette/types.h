/*********************************************************************************
 * File:    types.h
 * Brief:   HAL 导出宏与公共状态码
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
#ifndef SONETTE_TYPES_H
#define SONETTE_TYPES_H

/*************************************include************************************/

/* Standard */
#ifdef __cplusplus
#include <cstdint>
#else
#include <stdint.h>
#endif

#if defined(_WIN32)
#  if defined(SONETTE_HAL_BUILD)
#    define SONETTE_API __declspec(dllexport)
#  else
#    define SONETTE_API __declspec(dllimport)
#  endif
#else
#  define SONETTE_API __attribute__((visibility("default")))
#endif

/* 返回码: 0 成功, 负数失败 */
enum SonetteStatus
{
    SONETTE_OK = 0, /* 已发送的 input 命令等待设备端退出码 0，界面变化由上层验证 */
    SONETTE_ERR_INVALID_ARG = -1, /* 参数非法(空 handle / 非法数值) */
    SONETTE_ERR_NO_ADB = -2,      /* 找不到 adb 可执行文件 */
    SONETTE_ERR_NO_DEVICE = -3,   /* adb 可用但没有可用的设备 */
    SONETTE_ERR_SPAWN = -4,       /* 进程创建失败 */
    SONETTE_ERR_TIMEOUT = -5,     /* adb 命令超时 */
    SONETTE_ERR_IO = -6,          /* 写入/查询失败(设备掉线等) */
    SONETTE_ERR_STATE = -7,       /* 未初始化或已失效 */
    SONETTE_ERR_BUFFER = -8       /* 调用方缓冲区不足(所需尺寸已写入出参) */
};

#endif /* SONETTE_TYPES_H */
