/*********************************************************************************
 * File:    vision.h
 * Brief:   HAL 内部头 —— 视觉模块(YOLO + TFLite)状态与共享机制
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
#ifndef __SONETTE_HAL_INTERNAL_VISION_H__
#define __SONETTE_HAL_INTERNAL_VISION_H__

/*************************************include************************************/
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "../interface.h"

/*
 * 一、为什么不 include TensorFlow Lite 的头文件
 *     HAL 承诺"编译一次, 长期不更新", 因此不在编译期依赖 TFLite 的 .h / .lib:
 *     运行时用 LoadLibrary 打开 tensorflowlite_c.dll, 用 GetProcAddress 取函数。
 *     好处是不必囤 TFLite 头文件、不受 MSVC/MinGW 导入库差异影响、升级 TFLite 只换 DLL。
 *     代价是下面这几个类型/枚举要按 TFLite C API 的定义手写一遍, 它们属于稳定 ABI。
 *
 * 二、这几个定义的出处
 *     tensorflow/lite/core/c/common.h (TfLiteType / TfLiteStatus / TfLiteQuantizationParams)
 *     顺序不能改 —— 枚举值就是 ABI。
 */

/* ─────────────────────────────────────────────────────────────
 * TFLite C API 的最小声明
 * ───────────────────────────────────────────────────────────── */
struct TfLiteModel;
struct TfLiteInterpreter;
struct TfLiteInterpreterOptions;
struct TfLiteTensor;

typedef enum TfLiteType
{
    kTfLiteNoType = 0,
    kTfLiteFloat32 = 1,
    kTfLiteInt32 = 2,
    kTfLiteUInt8 = 3,
    kTfLiteInt64 = 4,
    kTfLiteString = 5,
    kTfLiteBool = 6,
    kTfLiteInt16 = 7,
    kTfLiteComplex64 = 8,
    kTfLiteInt8 = 9,
    kTfLiteFloat16 = 10,
    kTfLiteFloat64 = 11,
    kTfLiteComplex128 = 12,
    kTfLiteUInt64 = 13,
    kTfLiteResource = 14,
    kTfLiteVariant = 15,
} TfLiteType;

typedef enum TfLiteStatus
{
    kTfLiteOk = 0,
    kTfLiteError = 1,
    kTfLiteDelegateError = 2,
    kTfLiteApplicationError = 3,
    kTfLiteDelegateDataNotFound = 4,
    kTfLiteDelegateDataWriteError = 5,
    kTfLiteDelegateDataReadError = 6,
    kTfLiteUnresolvedOps = 7,
    kTfLiteCancelled = 8,
} TfLiteStatus;

typedef struct TfLiteQuantizationParams
{
    float scale;
    int32_t zero_point;
} TfLiteQuantizationParams;

/* 运行时解析出来的函数表 */
struct TfliteApi
{
    void* library = nullptr;

    TfLiteModel* (*ModelCreate)(const void* model_data, size_t model_size) = nullptr;
    void (*ModelDelete)(TfLiteModel* model) = nullptr;

    TfLiteInterpreterOptions* (*InterpreterOptionsCreate)() = nullptr;
    void (*InterpreterOptionsDelete)(TfLiteInterpreterOptions* options) = nullptr;
    void (*InterpreterOptionsSetNumThreads)(TfLiteInterpreterOptions* options, int32_t num_threads) =
        nullptr;

    TfLiteInterpreter* (*InterpreterCreate)(
        const TfLiteModel* model, const TfLiteInterpreterOptions* optional_options) = nullptr;
    void (*InterpreterDelete)(TfLiteInterpreter* interpreter) = nullptr;
    TfLiteStatus (*InterpreterAllocateTensors)(TfLiteInterpreter* interpreter) = nullptr;
    TfLiteStatus (*InterpreterInvoke)(TfLiteInterpreter* interpreter) = nullptr;
    TfLiteTensor* (*InterpreterGetInputTensor)(const TfLiteInterpreter* interpreter, int32_t index) =
        nullptr;
    TfLiteTensor* (*InterpreterGetOutputTensor)(const TfLiteInterpreter* interpreter, int32_t index) =
        nullptr;

    int32_t (*InterpreterGetInputTensorCount)(const TfLiteInterpreter*) = nullptr;
    int32_t (*InterpreterGetOutputTensorCount)(const TfLiteInterpreter*) = nullptr;
    size_t (*TensorByteSize)(const TfLiteTensor*) = nullptr;
    TfLiteType (*TensorType)(const TfLiteTensor* tensor) = nullptr;
    int32_t (*TensorNumDims)(const TfLiteTensor* tensor) = nullptr;
    int32_t (*TensorDim)(const TfLiteTensor* tensor, int32_t dim_index) = nullptr;
    TfLiteQuantizationParams (*TensorQuantizationParams)(const TfLiteTensor* tensor) = nullptr;
    void* (*TensorData)(const TfLiteTensor* tensor) = nullptr;

    bool loaded = false;
};

/* ─────────────────────────────────────────────────────────────
 * 视觉模块状态(不透明句柄的真实类型)
 * ───────────────────────────────────────────────────────────── */
struct SonetteVision
{
    TfliteApi api;             /* 运行时函数表 */
    TfLiteModel* model = nullptr;
    TfLiteInterpreterOptions* options = nullptr;
    TfLiteInterpreter* interpreter = nullptr;

    std::vector<char> model_buffer;      /* 模型文件内容, 必须存活到 Model 销毁 */
    std::vector<float> dequant_buffer;   /* INT8 输出反量化中转 */
    std::vector<std::string> labels;     /* 类别名, 从 labels 文件读入 */

    int32_t input_width = 320;      /* 模型输入尺寸, 从张量读取 */
    int32_t input_height = 320;
    int32_t input_channels = 3;
    bool input_int8 = false;
    float input_scale = 1.0f / 255.0f;
    int32_t input_zero = -128;

    int32_t output_rank = 0;
    int32_t output_dims[3]{};
    size_t output_bytes = 0;
    bool output_int8 = false;
    float output_scale = 1.0f;
    int32_t output_zero = 0;

    float conf_threshold = 0.4f;  /* 与 Ref/Sonette 的 yolo_bridge 默认值一致 */
    float iou_threshold = 0.45f;

    bool ready = false;
    int32_t status = SONETTE_OK;
    std::string error;

    std::mutex mutex;

    void vsHAL_Vision_SetOk()
    {
        status = SONETTE_OK;
        error.clear();
    }

    int32_t u8sHAL_Vision_SetError(int32_t code, const std::string& message)
    {
        status = code;
        error = message;
        return code;
    }
};

namespace sonette::internal
{

    /***********************************************************
    * Function:    bsHAL_Vision_LoadTflite(TfliteApi* api)
    * comment:     运行时加载 tensorflowlite_c.dll 并解析全部函数指针
    * input:       api函数表出参
    * output:      true 表示全部解析成功
    ***********************************************************/
    bool bsHAL_Vision_LoadTflite(TfliteApi* api);

    /***********************************************************
    * Function:    vsHAL_Vision_FreeTflite(TfliteApi* api)
    * comment:     释放 TFLite 动态库句柄
    * input:       api函数表
    * output:      无
    ***********************************************************/
    void vsHAL_Vision_FreeTflite(TfliteApi* api);

    /***********************************************************
    * Function:    bsHAL_Vision_ReadFile(const char* path, std::vector<char>* out)
    * comment:     按 UTF-8 路径读整个文件(内部用宽字符 API, 支持中文路径)
    * input:       path路径, out内容出参
    * output:      true 表示读取成功
    ***********************************************************/
    bool bsHAL_Vision_ReadFile(const char* path, std::vector<char>* out);

    /***********************************************************
    * Function:    bsHAL_Vision_LoadLabels(const char* path, std::vector<std::string>* out)
    * comment:     逐行读取类别名(忽略空行与 # 注释行)
    * input:       path路径, out类别名出参
    * output:      true 表示读取成功且至少有一个类别
    ***********************************************************/
    bool bsHAL_Vision_LoadLabels(const char* path, std::vector<std::string>* out);

    /***********************************************************
    * Function:    u8sHAL_Vision_InitModel(SonetteVision* vision, const char* model_path)
    * comment:     建解释器, 读完输入/输出张量的类型与量化参数
    * input:       vision对象, model_path模型路径
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t u8sHAL_Vision_InitModel(SonetteVision* vision, const char* model_path);

    /***********************************************************
    * Function:    u8sHAL_Vision_Detect(SonetteVision* vision, const uint8_t* bgr,
    *                                   int32_t width, int32_t height, float* out_boxes,
    *                                   int32_t max_boxes, int32_t* out_count)
    * comment:     预处理(缩放到模型输入) → 推理 → 解析 → NMS, 结果按 [x1,y1,x2,y2,conf,cls]
    * input:       vision对象, bgr原图, 宽高, 输出缓冲与容量
    * output:      SONETTE_OK 或错误码; 框数为 0 也是成功
    ***********************************************************/
    int32_t u8sHAL_Vision_Detect(
        SonetteVision* vision,
        const uint8_t* bgr,
        int32_t width,
        int32_t height,
        float* out_boxes,
        int32_t max_boxes,
        int32_t* out_count);

} // namespace sonette::internal

#endif /* __SONETTE_HAL_INTERNAL_VISION_H__ */
