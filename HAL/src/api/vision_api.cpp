/*********************************************************************************
 * File:    vision_api.cpp
 * Brief:   视觉模块对外接口 —— YOLO 模型加载与目标检测
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <mutex>
#include <new>
#include <string>
#include <cstdint>
/* User */
#include "sonette/vision.h"
#include "vision/vision.h"

/********************************static functions********************************/
namespace
{
    /***********************************************************
    * Function:    s32sHAL_Vision_WithReady(SonetteVisionHandle handle, Function&& function)
    * comment:     公共入口: 校验句柄与就绪状态并加锁
    * input:       handle-视觉句柄，function-持锁期间执行的动作
    * output:      错误码, 或lambda的返回值
    ***********************************************************/
    template <typename Function>
    int32_t s32sHAL_Vision_WithReady(SonetteVisionHandle handle, Function&& function)
    {
        auto* vision = reinterpret_cast<SonetteVision*>(handle);
        if (vision == nullptr)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(vision->mutex);
        if (!vision->ready)
        {
            return vision->s32sHAL_Vision_SetError(
                SONETTE_ERR_STATE, vision->error.empty() ? "视觉模块未就绪" : vision->error);
        }
        return function(vision);
    }   /* end of function "s32sHAL_Vision_WithReady" */
}   /* namespace */

/********************************global interface********************************/
extern "C"
{
    /***********************************************************
    * Function:    pgHAL_Create_Vision(const char* model_path, const char* labels_path)
    * comment:     加载 TFLite 模型与标签, 建立视觉句柄
    * input:       model_path-模型路径，labels_path-标签文件路径
    * output:      handle; 仅内存不足返回 NULL, 其它失败需查 GetLastStatus
    ***********************************************************/
    SONETTE_API SonetteVisionHandle pgHAL_Create_Vision(const char* model_path, const char* labels_path)
    {
        auto* vision = new (std::nothrow) SonetteVision();
        if (vision == nullptr)
        {
            return nullptr;
        }

        if (!sonette::internal::bsHAL_Vision_LoadTflite(&vision->api))
        {
            vision->status = SONETTE_ERR_IO;
            vision->error = "加载 tensorflowlite_c.dll 失败: 请把该 DLL 放到可执行文件目录或 PATH 中";
            return vision;
        }

        if (!sonette::internal::bsHAL_Vision_LoadLabels(labels_path, &vision->labels))
        {
            vision->status = SONETTE_ERR_IO;
            vision->error = std::string("读取标签文件失败: ") + (labels_path != nullptr ? labels_path : "(null)");
            return vision;
        }

        if (sonette::internal::s32sHAL_Vision_InitModel(vision, model_path) != SONETTE_OK)
        {
            return vision;
        }

        vision->ready = true;
        vision->vsHAL_Vision_SetOk();
        return vision;
    }   /* end of function "pgHAL_Create_Vision" */

    /***********************************************************
    * Function:    vgHAL_Destroy_Vision(SonetteVisionHandle handle)
    * comment:     释放解释器、模型与动态库句柄
    * input:       handle-视觉句柄
    * output:      无
    ***********************************************************/
    SONETTE_API void vgHAL_Destroy_Vision(SonetteVisionHandle handle)
    {
        auto* vision = reinterpret_cast<SonetteVision*>(handle);
        if (vision == nullptr)
        {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(vision->mutex);
            vision->ready = false;
            if (vision->interpreter != nullptr)
            {
                vision->api.InterpreterDelete(vision->interpreter);
                vision->interpreter = nullptr;
            }
            if (vision->options != nullptr)
            {
                vision->api.InterpreterOptionsDelete(vision->options);
                vision->options = nullptr;
            }
            if (vision->model != nullptr)
            {
                vision->api.ModelDelete(vision->model);
                vision->model = nullptr;
            }
            sonette::internal::vsHAL_Vision_FreeTflite(&vision->api);
        }
        delete vision;
    }   /* end of function "vgHAL_Destroy_Vision" */

    /***********************************************************
    * Function:    s32gHAL_Vision_GetLastStatus(SonetteVisionHandle handle)
    * comment:     最近一次操作的状态码
    * input:       handle-视觉句柄
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Vision_GetLastStatus(SonetteVisionHandle handle)
    {
        auto* vision = reinterpret_cast<SonetteVision*>(handle);
        return vision != nullptr ? vision->status : SONETTE_ERR_INVALID_ARG;
    }   /* end of function "s32gHAL_Vision_GetLastStatus" */

    /***********************************************************
    * Function:    strgHAL_Vision_GetLastError(SonetteVisionHandle handle)
    * comment:     最近一次错误的描述
    * input:       handle-视觉句柄
    * output:      UTF-8 字符串
    ***********************************************************/
    SONETTE_API const char* strgHAL_Vision_GetLastError(SonetteVisionHandle handle)
    {
        auto* vision = reinterpret_cast<SonetteVision*>(handle);
        return vision != nullptr ? vision->error.c_str() : "";
    }   /* end of function "strgHAL_Vision_GetLastError" */

    /***********************************************************
    * Function:    s32gHAL_Vision_GetInputWidth(SonetteVisionHandle handle)
    * comment:     模型输入宽度(从张量读取, 不是写死的)
    * input:       handle-视觉句柄
    * output:      像素宽度
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Vision_GetInputWidth(SonetteVisionHandle handle)
    {
        auto* vision = reinterpret_cast<SonetteVision*>(handle);
        return vision != nullptr ? vision->input_width : 0;
    }   /* end of function "s32gHAL_Vision_GetInputWidth" */

    /***********************************************************
    * Function:    s32gHAL_Vision_GetInputHeight(SonetteVisionHandle handle)
    * comment:     模型输入高度
    * input:       handle-视觉句柄
    * output:      像素高度
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Vision_GetInputHeight(SonetteVisionHandle handle)
    {
        auto* vision = reinterpret_cast<SonetteVision*>(handle);
        return vision != nullptr ? vision->input_height : 0;
    }   /* end of function "s32gHAL_Vision_GetInputHeight" */

    /***********************************************************
    * Function:    s32gHAL_Vision_GetLabelCount(SonetteVisionHandle handle)
    * comment:     类别数量
    * input:       handle-视觉句柄
    * output:      类别数
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Vision_GetLabelCount(SonetteVisionHandle handle)
    {
        auto* vision = reinterpret_cast<SonetteVision*>(handle);
        return vision != nullptr ? static_cast<int32_t>(vision->labels.size()) : 0;
    }   /* end of function "s32gHAL_Vision_GetLabelCount" */

    /***********************************************************
    * Function:    s32gHAL_Vision_GetOutputDims(SonetteVisionHandle handle, int32_t* dims, int32_t capacity)
    * comment:     取输出张量的维度形状, 用于核对模型布局是否为 [1, 4+C, N]
    * input:       handle-视觉句柄，dims-维度输出指针，capacity-可写维数
    * output:      维度个数; 负数为错误码
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Vision_GetOutputDims(SonetteVisionHandle handle, int32_t* dims, int32_t capacity)
    {
        auto* vision = reinterpret_cast<SonetteVision*>(handle);
        if (vision == nullptr)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(vision->mutex);
        if (!vision->ready)
        {
            return SONETTE_ERR_STATE;
        }
        const TfLiteTensor* output =
            vision->api.InterpreterGetOutputTensor(vision->interpreter, 0);
        if (output == nullptr)
        {
            return SONETTE_ERR_IO;
        }
        const int32_t count = vision->api.TensorNumDims(output);
        if (dims != nullptr && capacity > 0)
        {
            for (int32_t i = 0; i < count && i < capacity; ++i)
            {
                dims[i] = vision->api.TensorDim(output, i);
            }
        }
        return static_cast<int32_t>(count);
    }   /* end of function "s32gHAL_Vision_GetOutputDims" */

    /***********************************************************
    * Function:    strgHAL_Vision_GetLabel(SonetteVisionHandle handle, int32_t cls_id)
    * comment:     取某个类别的名称
    * input:       handle-视觉句柄，cls_id-类别下标
    * output:      类别名; 越界返回空串
    ***********************************************************/
    SONETTE_API const char* strgHAL_Vision_GetLabel(SonetteVisionHandle handle, int32_t cls_id)
    {
        auto* vision = reinterpret_cast<SonetteVision*>(handle);
        if (vision == nullptr || cls_id < 0 || cls_id >= static_cast<int32_t>(vision->labels.size()))
        {
            return "";
        }
        return vision->labels[static_cast<size_t>(cls_id)].c_str();
    }   /* end of function "strgHAL_Vision_GetLabel" */

    /***********************************************************
    * Function:    s32gHAL_Vision_SetThreshold(SonetteVisionHandle handle, float conf, float iou)
    * comment:     设置置信度与 NMS 的 IoU 阈值
    * input:       handle-视觉句柄，conf-置信度阈值，iou-交并比阈值
    * output:      SONETTE_OK / SONETTE_ERR_INVALID_ARG
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Vision_SetThreshold(SonetteVisionHandle handle, float conf, float iou)
    {
        auto* vision = reinterpret_cast<SonetteVision*>(handle);
        if (vision == nullptr || conf < 0.0f || conf > 1.0f || iou < 0.0f || iou > 1.0f)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(vision->mutex);
        vision->conf_threshold = conf;
        vision->iou_threshold = iou;
        vision->vsHAL_Vision_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32gHAL_Vision_SetThreshold" */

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
        int32_t* out_count)
    {
        return s32sHAL_Vision_WithReady(handle, [=](SonetteVision* vision) {
            return sonette::internal::s32sHAL_Vision_Detect(
                vision, bgr, width, height, out_boxes, max_boxes, out_count);
        });
    }   /* end of function "s32gHAL_Vision_Detect" */
}   /* extern "C" */
