/*********************************************************************************
 * File:    vision.h
 * Brief:   视觉推理、模板与颜色匹配接口
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
#ifndef SONETTE_VISION_H
#define SONETTE_VISION_H

/*************************************include************************************/
/* Standard */
#ifdef __cplusplus
#include <cstdint>
#else
#include <stdint.h>
#endif
/* User */
#include "types.h"

/* ═════════════════════════════════════════════════════════════
 * 视觉模块(YOLO / TFLite)
 * 与设备句柄独立: 一台设备可以配一个视觉句柄, 也可以不配。
 * 依赖运行时的 tensorflowlite_c.dll(放到可执行文件目录或 PATH)。
 * ═════════════════════════════════════════════════════════════ */

/* 不透明句柄: 一个已加载的 YOLO 模型实例 */
typedef struct SonetteVision* SonetteVisionHandle;

#ifdef __cplusplus
extern "C"
{
#endif

/***********************************************************
* Function:    pgHAL_Create_Vision(const char* model_path, const char* labels_path)
* comment:     加载 TFLite 模型与标签, 建立视觉句柄
* input:       model_path-模型路径，labels_path-标签文件路径
* output:      handle; 仅内存不足返回 NULL, 其它失败需查 GetLastStatus
***********************************************************/
SONETTE_API SonetteVisionHandle pgHAL_Create_Vision(const char* model_path, const char* labels_path);

/***********************************************************
* Function:    vgHAL_Destroy_Vision(SonetteVisionHandle handle)
* comment:     释放解释器、模型与动态库句柄
* input:       handle-视觉句柄
* output:      无
***********************************************************/
SONETTE_API void vgHAL_Destroy_Vision(SonetteVisionHandle handle);

/***********************************************************
* Function:    s32gHAL_Vision_GetLastStatus(SonetteVisionHandle handle)
* comment:     最近一次操作的状态码
* input:       handle-视觉句柄
* output:      SonetteStatus
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_GetLastStatus(SonetteVisionHandle handle);

/***********************************************************
* Function:    strgHAL_Vision_GetLastError(SonetteVisionHandle handle)
* comment:     最近一次错误的描述
* input:       handle-视觉句柄
* output:      UTF-8 字符串
***********************************************************/
SONETTE_API const char* strgHAL_Vision_GetLastError(SonetteVisionHandle handle);

/***********************************************************
* Function:    s32gHAL_Vision_GetInputWidth(SonetteVisionHandle handle)
* comment:     模型输入宽度(从张量读取, 不是写死的)
* input:       handle-视觉句柄
* output:      像素宽度
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_GetInputWidth(SonetteVisionHandle handle);

/***********************************************************
* Function:    s32gHAL_Vision_GetInputHeight(SonetteVisionHandle handle)
* comment:     模型输入高度
* input:       handle-视觉句柄
* output:      像素高度
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_GetInputHeight(SonetteVisionHandle handle);

/***********************************************************
* Function:    s32gHAL_Vision_GetLabelCount(SonetteVisionHandle handle)
* comment:     类别数量
* input:       handle-视觉句柄
* output:      类别数
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_GetLabelCount(SonetteVisionHandle handle);

/***********************************************************
* Function:    s32gHAL_Vision_GetOutputDims(SonetteVisionHandle handle, int32_t* dims, int32_t capacity)
* comment:     取输出张量的维度形状, 用于核对模型布局是否为 [1, 4+C, N]
* input:       handle-视觉句柄，dims-维度输出指针，capacity-可写维数
* output:      维度个数; 负数为错误码
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_GetOutputDims(SonetteVisionHandle handle, int32_t* dims, int32_t capacity);

/***********************************************************
* Function:    strgHAL_Vision_GetLabel(SonetteVisionHandle handle, int32_t cls_id)
* comment:     取某个类别的名称
* input:       handle-视觉句柄，cls_id-类别下标
* output:      类别名; 越界返回空串
***********************************************************/
SONETTE_API const char* strgHAL_Vision_GetLabel(SonetteVisionHandle handle, int32_t cls_id);

/***********************************************************
* Function:    s32gHAL_Vision_SetThreshold(SonetteVisionHandle handle, float conf, float iou)
* comment:     设置置信度与 NMS 的 IoU 阈值
* input:       handle-视觉句柄，conf-置信度阈值，iou-交并比阈值
* output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_SetThreshold(SonetteVisionHandle handle, float conf, float iou);

/***********************************************************
* Function:    s32gHAL_Vision_Detect(SonetteVisionHandle handle, const uint8_t* bgr, * int32_t width, int32_t height, float* out_boxes, * int32_t max_boxes, int32_t* out_count)
* comment:     对一帧 BGR 图像做检测; 结果按 [x1,y1,x2,y2,conf,cls_id] 每框 6 个 float 写入
* input:       handle-视觉句柄，bgr-原图指针，width-原图宽度，height-原图高度，out_boxes-每框 6 个浮点数的输出缓冲区，max_boxes-可容纳框数，out_count-实际框数输出指针
* output:      SONETTE_OK 或错误码
***********************************************************/
SONETTE_API int32_t s32gHAL_Vision_Detect(
    SonetteVisionHandle handle,
    const uint8_t* bgr,
    int32_t width,
    int32_t height,
    float* out_boxes,
    int32_t max_boxes,
    int32_t* out_count);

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
    int32_t* x, int32_t* y, float* score);

/***********************************************************
* Function:    s32gHAL_Match_MatchColor(const uint8_t* image, int32_t w, int32_t h, uint32_t rgb, int32_t tolerance, float* ratio)
* comment:     颜色匹配检查
* input:       image-搜索区域，w-搜索区域宽，h-搜索区域高，rgb-目标颜色，tolerance-颜色容差，ratio-匹配像素占比
* output:      SONETTE_OK / SONETTE_ERR_IO / SONETTE_ERR_INVALID_ARG
***********************************************************/
SONETTE_API int32_t s32gHAL_Match_MatchColor(
    const uint8_t* image, int32_t w, int32_t h, uint32_t rgb, int32_t tolerance, float* ratio);

#ifdef __cplusplus
}   /* extern "C" */
#endif

#endif /* SONETTE_VISION_H */
