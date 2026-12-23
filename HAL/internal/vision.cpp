/*********************************************************************************
 * File:    vision.cpp
 * Brief:   视觉模块内部实现 —— TFLite 动态加载、模型初始化、预处理、推理、NMS
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if !defined(_WIN32)
#  error "HAL: 视觉模块当前仅实现 Windows 后端"
#endif

#ifndef NOMINMAX
#  define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "vision.h"

/*
 * 移植来源: Ref/Sonette/cpp/yolo_bridge.cpp
 * 相对原实现的改动(都是为了符合 HAL 的约定):
 *   1. 全局状态 → SonetteVision 句柄, 支持多实例;
 *   2. 标签从 C++ 源码里搬到 labels 文件(原实现硬编码 28 个标签);
 *   3. 输入尺寸从张量读取(原实现写死 320x320);
 *   4. 接受任意分辨率原图, 内部做双线性缩放(原实现要求调用方先 resize 成 320x320,
 *      否则只读到原图左上角 320x320 区域 —— 这是个隐藏的坑);
 *   5. TFLite 改为运行时动态加载, 不再依赖导入库;
 *   6. 阈值可配置(原实现 conf/iou 是编译期常量)。
 */

namespace
{
    constexpr int32_t kDefaultThreads = 4;

    /***********************************************************
    * Function:    strsHAL_Vision_Utf8ToWide(const std::string& text)
    * comment:     UTF-8 → UTF-16, 供 Windows 宽字符 API 使用
    * input:       UTF-8 字符串
    * output:      宽字符串(空输入返回空)
    * note:        device.cpp 里有一份同功能的静态实现, 这里保持模块独立, 暂不合并
    ***********************************************************/
    std::wstring strsHAL_Vision_Utf8ToWide(const std::string& text)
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
    }

    /***********************************************************
    * Function:    bsHAL_Vision_Resolve(HMODULE library, const char* name, Function* out)
    * comment:     解析一个导出函数; 不存在则返回 false
    * input:       library模块, name符号名, out函数指针出参
    * output:      true 表示解析成功
    ***********************************************************/
    template <typename Function>
    bool bsHAL_Vision_Resolve(HMODULE library, const char* name, Function* out)
    {
        const FARPROC entry = ::GetProcAddress(library, name);
        if (entry == nullptr)
        {
            return false;
        }
        /* FARPROC → 具体函数指针不做强制转换: 用 memcpy 拷贝位模式, 避免 -Wcast-function-type,
         * 这也是 POSIX dlsym 的标准写法 */
        static_assert(sizeof(Function) == sizeof(entry), "函数指针与 FARPROC 大小必须一致");
        std::memcpy(out, &entry, sizeof(entry));
        return true;
    }

    /***********************************************************
    * Function:    vsHAL_Vision_Quantize(float value, float scale, int32_t zero)
    * comment:     把 [0,1] 的 float 量化成 int8
    * input:       value原值, scale量化步长, zero零点
    * output:      int8 量化值
    ***********************************************************/
    int8_t vsHAL_Vision_Quantize(float value, float scale, int32_t zero)
    {
        const int32_t quantized =
            static_cast<int32_t>(std::lround((std::min)(value / scale, 255.0f))) + zero;
        if (quantized < -128)
        {
            return static_cast<int8_t>(-128);
        }
        if (quantized > 127)
        {
            return static_cast<int8_t>(127);
        }
        return static_cast<int8_t>(quantized);
    }

    /***********************************************************
    * Function:    vsHAL_Vision_Dequantize(int8_t value, float scale, int32_t zero)
    * comment:     int8 反量化为 float
    * input:       value量化值, scale量化步长, zero零点
    * output:      反量化后的 float
    ***********************************************************/
    float vsHAL_Vision_Dequantize(int8_t value, float scale, int32_t zero)
    {
        return (static_cast<float>(value) - static_cast<float>(zero)) * scale;
    }

    /* NMS 用的中间结构 */
    struct DetectionBox
    {
        float x1;
        float y1;
        float x2;
        float y2;
        float conf;
        int32_t cls_id;
    };

    /***********************************************************
    * Function:    vsHAL_Vision_Iou(const DetectionBox& a, const DetectionBox& b)
    * comment:     计算两个框的交并比
    * input:       两个检测框
    * output:      0~1 的 IoU
    ***********************************************************/
    float vsHAL_Vision_Iou(const DetectionBox& a, const DetectionBox& b)
    {
        const float inter_x1 = (std::max)(a.x1, b.x1);
        const float inter_y1 = (std::max)(a.y1, b.y1);
        const float inter_x2 = (std::min)(a.x2, b.x2);
        const float inter_y2 = (std::min)(a.y2, b.y2);

        const float inter_w = (std::max)(0.0f, inter_x2 - inter_x1);
        const float inter_h = (std::max)(0.0f, inter_y2 - inter_y1);
        const float inter_area = inter_w * inter_h;

        const float area_a = (std::max)(0.0f, a.x2 - a.x1) * (std::max)(0.0f, a.y2 - a.y1);
        const float area_b = (std::max)(0.0f, b.x2 - b.x1) * (std::max)(0.0f, b.y2 - b.y1);
        const float union_area = area_a + area_b - inter_area;

        return union_area > 0.0f ? inter_area / union_area : 0.0f;
    }

    /***********************************************************
    * Function:    vsHAL_Vision_NonMaxSuppression(std::vector<DetectionBox>* boxes, float iou_threshold)
    * comment:     按置信度降序, 同类且 IoU 超阈值的框被抑制
    * input:       boxes候选框(原地过滤), iou_threshold阈值
    * output:      无
    ***********************************************************/
    void vsHAL_Vision_NonMaxSuppression(std::vector<DetectionBox>* boxes, float iou_threshold)
    {
        std::vector<DetectionBox>& list = *boxes;
        std::sort(
            list.begin(), list.end(), [](const DetectionBox& a, const DetectionBox& b) {
                return a.conf > b.conf;
            });

        std::vector<bool> keep(list.size(), true);
        for (size_t i = 0; i < list.size(); ++i)
        {
            if (!keep[i])
            {
                continue;
            }
            for (size_t j = i + 1; j < list.size(); ++j)
            {
                if (!keep[j] || list[i].cls_id != list[j].cls_id)
                {
                    continue;
                }
                if (vsHAL_Vision_Iou(list[i], list[j]) > iou_threshold)
                {
                    keep[j] = false;
                }
            }
        }

        std::vector<DetectionBox> result;
        result.reserve(list.size());
        for (size_t i = 0; i < list.size(); ++i)
        {
            if (keep[i])
            {
                result.push_back(list[i]);
            }
        }
        list.swap(result);
    }

    /***********************************************************
    * Function:    vsHAL_Vision_FillInput(SonetteVision* vision, const uint8_t* bgr,
    *                                     int32_t width, int32_t height)
    * comment:     把任意分辨率的 BGR 原图双线性缩放到模型输入, 转 RGB 后写入张量
    * input:       vision对象, bgr原图, 宽高
    * output:      无
    * note:        行为对齐 cv2.resize(INTER_LINEAR) + BGR2RGB, 与 Sonette 现有 Python 管线一致
    ***********************************************************/
    void vsHAL_Vision_FillInput(
        SonetteVision* vision, const uint8_t* bgr, int32_t width, int32_t height)
    {
        const TfLiteTensor* tensor = vision->api.InterpreterGetInputTensor(vision->interpreter, 0);
        void* tensor_data = vision->api.TensorData(tensor);

        const int32_t out_w = vision->input_width;
        const int32_t out_h = vision->input_height;
        const float scale_x = static_cast<float>(width) / static_cast<float>(out_w);
        const float scale_y = static_cast<float>(height) / static_cast<float>(out_h);
        const int32_t src_stride = width * 3;

        auto* out_int8 = static_cast<int8_t*>(tensor_data);
        auto* out_float = static_cast<float*>(tensor_data);

        for (int32_t dy = 0; dy < out_h; ++dy)
        {
            float fy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
            if (fy < 0.0f)
            {
                fy = 0.0f;
            }
            const int32_t y0 = static_cast<int32_t>(fy);
            const int32_t y1 = (y0 + 1 < height) ? y0 + 1 : y0;
            const float wy = fy - static_cast<float>(y0);

            for (int32_t dx = 0; dx < out_w; ++dx)
            {
                float fx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
                if (fx < 0.0f)
                {
                    fx = 0.0f;
                }
                const int32_t x0 = static_cast<int32_t>(fx);
                const int32_t x1 = (x0 + 1 < width) ? x0 + 1 : x0;
                const float wx = fx - static_cast<float>(x0);

                const uint8_t* p00 = bgr + static_cast<size_t>(y0) * src_stride + x0 * 3;
                const uint8_t* p01 = bgr + static_cast<size_t>(y0) * src_stride + x1 * 3;
                const uint8_t* p10 = bgr + static_cast<size_t>(y1) * src_stride + x0 * 3;
                const uint8_t* p11 = bgr + static_cast<size_t>(y1) * src_stride + x1 * 3;

                const size_t dst = (static_cast<size_t>(dy) * out_w + dx) * 3;
                for (int32_t channel = 0; channel < 3; ++channel)
                {
                    /* BGR -> RGB: 目标第 0 通道取原图 B(下标 2) */
                    const int32_t source_channel = 2 - channel;
                    const float top =
                        (1.0f - wx) * p00[source_channel] + wx * p01[source_channel];
                    const float bottom =
                        (1.0f - wx) * p10[source_channel] + wx * p11[source_channel];
                    const float value = ((1.0f - wy) * top + wy * bottom) / 255.0f;

                    if (vision->input_int8)
                    {
                        out_int8[dst + channel] =
                            vsHAL_Vision_Quantize(value, vision->input_scale, vision->input_zero);
                    }
                    else
                    {
                        out_float[dst + channel] = value;
                    }
                }
            }
        }
    }

    /***********************************************************
    * Function:    u8sHAL_Vision_DecodeFlat(SonetteVision* vision, float* out_boxes,
    *                                       int32_t max_boxes, int32_t* out_count)
    * comment:     解析 (N,6) 形状的输出(部分导出的模型直接给 [x1,y1,x2,y2,conf,cls])
    * input:       vision对象, 输出缓冲与容量
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t u8sHAL_Vision_DecodeFlat(
        SonetteVision* vision, float* out_boxes, int32_t max_boxes, int32_t* out_count)
    {
        const TfLiteTensor* output =
            vision->api.InterpreterGetOutputTensor(vision->interpreter, 0);
        const int32_t rows = vision->api.TensorDim(output, 0);
        const int32_t cols = vision->api.TensorDim(output, 1);
        if (cols < 6)
        {
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "输出张量列数不足 6, 无法解析");
        }

        int32_t count = 0;
        if (vision->api.TensorType(output) == kTfLiteInt8)
        {
            const auto* data = static_cast<const int8_t*>(vision->api.TensorData(output));
            for (int32_t i = 0; i < rows && count < max_boxes; ++i)
            {
                const float conf = vsHAL_Vision_Dequantize(
                    data[i * cols + 4], vision->output_scale, vision->output_zero);
                if (conf < vision->conf_threshold)
                {
                    continue;
                }
                for (int32_t j = 0; j < 6; ++j)
                {
                    out_boxes[count * 6 + j] = vsHAL_Vision_Dequantize(
                        data[i * cols + j], vision->output_scale, vision->output_zero);
                }
                ++count;
            }
        }
        else
        {
            const auto* data = static_cast<const float*>(vision->api.TensorData(output));
            for (int32_t i = 0; i < rows && count < max_boxes; ++i)
            {
                const float conf = data[i * cols + 4];
                if (conf < vision->conf_threshold)
                {
                    continue;
                }
                std::memcpy(out_boxes + count * 6, data + i * cols, 6 * sizeof(float));
                ++count;
            }
        }

        for (int32_t i = 0; i < count; ++i)
        {
            const float cls = out_boxes[i * 6 + 5];
            if (!std::isfinite(cls) || cls < 0 || cls >= static_cast<float>(vision->labels.size()) ||
                cls != std::floor(cls))
                return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "输出类别索引与标签不匹配");
        }
        *out_count = count;
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    u8sHAL_Vision_DecodeYolo(SonetteVision* vision, float* out_boxes,
    *                                       int32_t max_boxes, int32_t* out_count)
    * comment:     解析 (1, 4+C, N) 形状的 YOLO 原生输出: 取最大类别分 → 置信度过滤 → NMS
    * input:       vision对象, 输出缓冲与容量
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t u8sHAL_Vision_DecodeYolo(
        SonetteVision* vision, float* out_boxes, int32_t max_boxes, int32_t* out_count)
    {
        const TfLiteTensor* output =
            vision->api.InterpreterGetOutputTensor(vision->interpreter, 0);
        const int32_t features = vision->api.TensorDim(output, 1);
        const int32_t proposals = vision->api.TensorDim(output, 2);
        const int32_t classes = features - 4;
        if (classes <= 0 || proposals <= 0)
        {
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "输出张量形状异常");
        }

        const float* data = nullptr;
        if (vision->api.TensorType(output) == kTfLiteInt8)
        {
            const auto* quantized = static_cast<const int8_t*>(vision->api.TensorData(output));
            const size_t total = static_cast<size_t>(features) * static_cast<size_t>(proposals);
            vision->dequant_buffer.resize(total);
            for (size_t i = 0; i < total; ++i)
            {
                vision->dequant_buffer[i] =
                    vsHAL_Vision_Dequantize(quantized[i], vision->output_scale, vision->output_zero);
            }
            data = vision->dequant_buffer.data();
        }
        else
        {
            data = static_cast<const float*>(vision->api.TensorData(output));
        }

        std::vector<DetectionBox> boxes;
        for (int32_t i = 0; i < proposals; ++i)
        {
            const float* feature = data + i;

            float best_conf = 0.0f;
            int32_t best_cls = 0;
            for (int32_t c = 0; c < classes; ++c)
            {
                const float conf = feature[(4 + c) * proposals];
                if (conf > best_conf)
                {
                    best_conf = conf;
                    best_cls = static_cast<int32_t>(c);
                }
            }
            if (best_conf < vision->conf_threshold)
            {
                continue;
            }

            const float cx = feature[0 * proposals];
            const float cy = feature[1 * proposals];
            const float w = feature[2 * proposals];
            const float h = feature[3 * proposals];

            boxes.push_back({ cx - w / 2.0f, cy - h / 2.0f, cx + w / 2.0f, cy + h / 2.0f, best_conf, best_cls });
        }

        /* 有的导出把 xywh 归一化到 0~1(Ultralytics 的 TFLite 导出就是这样), 有的直接给像素。
         * 判据: 像素坐标在 320 输入下必然出现远大于 1 的值; 全部落在 [0,2] 就说明是归一化。
         * 不做这一步的话, 0.5/0.74 这种坐标会被当成 0.5 像素, 框全部塌到左上角。 */
        if (!boxes.empty())
        {
            float max_coord = 0.0f;
            for (const DetectionBox& box : boxes)
            {
                max_coord = (std::max)(max_coord, (std::max)(box.x2, box.y2));
            }
            if (max_coord <= 2.0f)
            {
                const float scale_x = static_cast<float>(vision->input_width);
                const float scale_y = static_cast<float>(vision->input_height);
                for (DetectionBox& box : boxes)
                {
                    box.x1 *= scale_x;
                    box.x2 *= scale_x;
                    box.y1 *= scale_y;
                    box.y2 *= scale_y;
                }
            }
        }

        vsHAL_Vision_NonMaxSuppression(&boxes, vision->iou_threshold);

        int32_t count = (std::min)(static_cast<int32_t>(boxes.size()), max_boxes);
        for (int32_t i = 0; i < count; ++i)
        {
            out_boxes[i * 6 + 0] = boxes[i].x1;
            out_boxes[i * 6 + 1] = boxes[i].y1;
            out_boxes[i * 6 + 2] = boxes[i].x2;
            out_boxes[i * 6 + 3] = boxes[i].y2;
            out_boxes[i * 6 + 4] = boxes[i].conf;
            out_boxes[i * 6 + 5] = static_cast<float>(boxes[i].cls_id);
        }
        *out_count = count;
        return SONETTE_OK;
    }
}   /* namespace */

namespace sonette::internal
{
    /***********************************************************
    * Function:    bsHAL_Vision_LoadTflite(TfliteApi* api)
    * comment:     打开 tensorflowlite_c.dll 并解析全部需要的函数
    * input:       api函数表出参
    * output:      true 表示全部解析成功
    * note:        DLL 由系统搜索顺序查找(可执行文件目录 → 当前目录 → PATH)
    ***********************************************************/
    bool bsHAL_Vision_LoadTflite(TfliteApi* api)
    {
        if (api == nullptr)
        {
            return false;
        }
        if (api->loaded)
        {
            return true;
        }

        HMODULE library = nullptr;

        /* 先找与本 DLL 同目录的 tensorflowlite_c.dll。
         * 不能只靠 LoadLibrary("tensorflowlite_c.dll") —— 带裸名字的加载走的是
         * "应用程序目录 + 系统目录 + PATH", 不含调用方 DLL 自己的目录。
         * 从 Python 里加载 sonette_control.dll 时, 应用目录是 python.exe 所在处,
         * 所以必须显式拼出自己所在目录, 否则会莫名其妙找不到 TFLite。 */
        {
            HMODULE self = nullptr;
            const BOOL got_self = ::GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                reinterpret_cast<LPCWSTR>(&bsHAL_Vision_LoadTflite), &self);
            if (got_self && self != nullptr)
            {
                wchar_t module_path[MAX_PATH] = {};
                if (::GetModuleFileNameW(self, module_path, MAX_PATH) > 0)
                {
                    std::wstring directory(module_path);
                    const size_t slash = directory.find_last_of(L"\\/");
                    if (slash != std::wstring::npos)
                    {
                        directory.resize(slash + 1);
                        directory += L"tensorflowlite_c.dll";
                        library = ::LoadLibraryW(directory.c_str());
                    }
                }
            }
        }

        if (library == nullptr)
        {
            library = ::LoadLibraryW(L"tensorflowlite_c.dll");
        }
        if (library == nullptr)
        {
            return false;
        }

        const bool resolved =
            bsHAL_Vision_Resolve(library, "TfLiteModelCreate", &api->ModelCreate) &&
            bsHAL_Vision_Resolve(library, "TfLiteModelDelete", &api->ModelDelete) &&
            bsHAL_Vision_Resolve(library, "TfLiteInterpreterOptionsCreate", &api->InterpreterOptionsCreate) &&
            bsHAL_Vision_Resolve(library, "TfLiteInterpreterOptionsDelete", &api->InterpreterOptionsDelete) &&
            bsHAL_Vision_Resolve(
                library, "TfLiteInterpreterOptionsSetNumThreads", &api->InterpreterOptionsSetNumThreads) &&
            bsHAL_Vision_Resolve(library, "TfLiteInterpreterCreate", &api->InterpreterCreate) &&
            bsHAL_Vision_Resolve(library, "TfLiteInterpreterDelete", &api->InterpreterDelete) &&
            bsHAL_Vision_Resolve(
                library, "TfLiteInterpreterAllocateTensors", &api->InterpreterAllocateTensors) &&
            bsHAL_Vision_Resolve(library, "TfLiteInterpreterInvoke", &api->InterpreterInvoke) &&
            bsHAL_Vision_Resolve(
                library, "TfLiteInterpreterGetInputTensor", &api->InterpreterGetInputTensor) &&
            bsHAL_Vision_Resolve(
                library, "TfLiteInterpreterGetOutputTensor", &api->InterpreterGetOutputTensor) &&
            bsHAL_Vision_Resolve(library, "TfLiteInterpreterGetInputTensorCount", &api->InterpreterGetInputTensorCount) &&
            bsHAL_Vision_Resolve(library, "TfLiteInterpreterGetOutputTensorCount", &api->InterpreterGetOutputTensorCount) &&
            bsHAL_Vision_Resolve(library, "TfLiteTensorByteSize", &api->TensorByteSize) &&
            bsHAL_Vision_Resolve(library, "TfLiteTensorType", &api->TensorType) &&
            bsHAL_Vision_Resolve(library, "TfLiteTensorNumDims", &api->TensorNumDims) &&
            bsHAL_Vision_Resolve(library, "TfLiteTensorDim", &api->TensorDim) &&
            bsHAL_Vision_Resolve(
                library, "TfLiteTensorQuantizationParams", &api->TensorQuantizationParams) &&
            bsHAL_Vision_Resolve(library, "TfLiteTensorData", &api->TensorData);

        if (!resolved)
        {
            ::FreeLibrary(library);
            return false;
        }

        api->library = library;
        api->loaded = true;
        return true;
    }

    /***********************************************************
    * Function:    vsHAL_Vision_FreeTflite(TfliteApi* api)
    * comment:     释放 TFLite 动态库句柄
    * input:       api函数表
    * output:      无
    ***********************************************************/
    void vsHAL_Vision_FreeTflite(TfliteApi* api)
    {
        if (api == nullptr || api->library == nullptr)
        {
            return;
        }
        ::FreeLibrary(static_cast<HMODULE>(api->library));
        api->library = nullptr;
        api->loaded = false;
    }

    /***********************************************************
    * Function:    bsHAL_Vision_ReadFile(const char* path, std::vector<char>* out)
    * comment:     按 UTF-8 路径读整个文件(内部走宽字符 API, 支持中文目录)
    * input:       path路径, out内容出参
    * output:      true 表示读取成功
    ***********************************************************/
    bool bsHAL_Vision_ReadFile(const char* path, std::vector<char>* out)
    {
        if (path == nullptr || out == nullptr)
        {
            return false;
        }
        const std::wstring wide_path = strsHAL_Vision_Utf8ToWide(path);
        if (wide_path.empty())
        {
            return false;
        }

        HANDLE file = ::CreateFileW(
            wide_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
        {
            return false;
        }

        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(file, &size) || size.QuadPart <= 0)
        {
            ::CloseHandle(file);
            return false;
        }

        out->resize(static_cast<size_t>(size.QuadPart));
        DWORD read = 0;
        const bool ok = ::ReadFile(file, out->data(), static_cast<DWORD>(out->size()), &read, nullptr) != 0 &&
                        read == out->size();
        ::CloseHandle(file);
        return ok;
    }

    /***********************************************************
    * Function:    bsHAL_Vision_LoadLabels(const char* path, std::vector<std::string>* out)
    * comment:     逐行读类别名; 忽略空行和以 # 开头的注释行
    * input:       path路径, out类别名出参
    * output:      true 表示读取成功且至少有一个类别
    ***********************************************************/
    bool bsHAL_Vision_LoadLabels(const char* path, std::vector<std::string>* out)
    {
        std::vector<char> content;
        if (!bsHAL_Vision_ReadFile(path, &content))
        {
            return false;
        }

        out->clear();
        std::string current;
        size_t index = 0;
        /* 跳过 UTF-8 BOM: 用户在记事本里存 labels.txt 会带上它, 不去掉会污染第一个类别名 */
        if (content.size() >= 3 && static_cast<uint8_t>(content[0]) == 0xEF &&
            static_cast<uint8_t>(content[1]) == 0xBB &&
            static_cast<uint8_t>(content[2]) == 0xBF)
        {
            index = 3;
        }
        for (; index < content.size(); ++index)
        {
            const char ch = content[index];
            if (ch == '\n')
            {
                if (!current.empty() && current.front() != '#')
                {
                    out->push_back(current);
                }
                current.clear();
                continue;
            }
            if (ch == '\r')
            {
                continue;
            }
            current.push_back(ch);
        }
        if (!current.empty() && current.front() != '#')
        {
            out->push_back(current);
        }
        return !out->empty();
    }

    /***********************************************************
    * Function:    u8sHAL_Vision_InitModel(SonetteVision* vision, const char* model_path)
    * comment:     读模型 → 建解释器 → 分配张量 → 记录输入输出类型与量化参数
    * input:       vision对象, model_path模型路径
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t u8sHAL_Vision_InitModel(SonetteVision* vision, const char* model_path)
    {
        if (!bsHAL_Vision_ReadFile(model_path, &vision->model_buffer))
        {
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, std::string("读取模型失败: ") + (model_path ? model_path : "(null)"));
        }

        vision->model = vision->api.ModelCreate(vision->model_buffer.data(), vision->model_buffer.size());
        if (vision->model == nullptr)
        {
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "TfLiteModelCreate 失败(模型格式不对?)");
        }

        vision->options = vision->api.InterpreterOptionsCreate();
        if (vision->options == nullptr)
        {
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "TfLiteInterpreterOptionsCreate 失败");
        }
        vision->api.InterpreterOptionsSetNumThreads(vision->options, kDefaultThreads);

        vision->interpreter = vision->api.InterpreterCreate(vision->model, vision->options);
        if (vision->interpreter == nullptr)
        {
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "TfLiteInterpreterCreate 失败");
        }

        if (vision->api.InterpreterAllocateTensors(vision->interpreter) != kTfLiteOk)
        {
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "TfLiteInterpreterAllocateTensors 失败");
        }

        const auto& api = vision->api;
        auto reject = [vision](const std::string& reason) {
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "模型不兼容: " + reason);
        };
        if (api.InterpreterGetInputTensorCount(vision->interpreter) != 1 ||
            api.InterpreterGetOutputTensorCount(vision->interpreter) != 1)
            return reject("需要单输入和单输出");

        // INT8 权重量化允许 Float32 边界。只按运行时报告的类型访问内存。
        auto validate = [&](const TfLiteTensor* t, bool& int8, float& scale, int32_t& zero) {
            if (!t || !api.TensorData(t))
                return false;
            const auto type = api.TensorType(t);
            int8 = type == kTfLiteInt8;
            if (!int8 && type != kTfLiteFloat32)
                return false;
            if (int8)
            {
                const auto q = api.TensorQuantizationParams(t);
                if (!std::isfinite(q.scale) || q.scale <= 0 || q.zero_point < -128 || q.zero_point > 127)
                    return false;
                scale = q.scale;
                zero = q.zero_point;
            }
            size_t bytes = int8 ? 1 : sizeof(float);
            for (int32_t i = 0; i < api.TensorNumDims(t); ++i)
            {
                const int32_t dim = api.TensorDim(t, i);
                if (dim <= 0 || bytes > INT32_MAX / static_cast<size_t>(dim))
                    return false;
                bytes *= dim;
            }
            return bytes == api.TensorByteSize(t);
        };
        const auto* input = api.InterpreterGetInputTensor(vision->interpreter, 0);
        if (!validate(input, vision->input_int8, vision->input_scale, vision->input_zero))
            return reject("输入类型、量化参数或字节数异常，仅支持 INT8 / Float32 接口");
        if (api.TensorNumDims(input) != 4 || api.TensorDim(input, 0) != 1 || api.TensorDim(input, 3) != 3)
            return reject("输入应为 [1,H,W,3]");
        vision->input_height = api.TensorDim(input, 1);
        vision->input_width = api.TensorDim(input, 2);
        vision->input_channels = 3;

        const auto* output = api.InterpreterGetOutputTensor(vision->interpreter, 0);
        if (!validate(output, vision->output_int8, vision->output_scale, vision->output_zero))
            return reject("输出类型、量化参数或字节数异常，仅支持 INT8 / Float32 接口");
        const int32_t rank = api.TensorNumDims(output);
        if (rank == 3 && api.TensorDim(output, 0) == 1)
        {
            const int32_t classes = api.TensorDim(output, 1) - 4;
            if (classes <= 0 || static_cast<size_t>(classes) != vision->labels.size())
                return reject("输出 [1,4+C,N] 类别数 " + std::to_string(classes) +
                              " 与标签数 " + std::to_string(vision->labels.size()) + " 不匹配");
        }
        else if (rank != 2 || api.TensorDim(output, 1) != 6)
            return reject("输出应为 [1,4+C,N] 或 [N,6]");
        vision->output_rank = rank;
        vision->output_bytes = api.TensorByteSize(output);
        for (int32_t i = 0; i < rank; ++i)
            vision->output_dims[i] = api.TensorDim(output, i);
        return SONETTE_OK;
    }

    /***********************************************************
    * Function:    u8sHAL_Vision_Detect(SonetteVision* vision, const uint8_t* bgr,
    *                                   int32_t width, int32_t height, float* out_boxes,
    *                                   int32_t max_boxes, int32_t* out_count)
    * comment:     预处理 → 推理 → 按输出维度分流解析
    * input:       vision对象, bgr原图, 宽高, 输出缓冲与容量
    * output:      SONETTE_OK 或错误码; 框数写入 out_count
    ***********************************************************/
    int32_t u8sHAL_Vision_Detect(
        SonetteVision* vision,
        const uint8_t* bgr,
        int32_t width,
        int32_t height,
        float* out_boxes,
        int32_t max_boxes,
        int32_t* out_count)
    {
        if (vision == nullptr || bgr == nullptr || out_boxes == nullptr || out_count == nullptr ||
            width <= 0 || height <= 0 || width > INT32_MAX / 3 / height || max_boxes <= 0 || max_boxes > INT32_MAX / 6)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        if (!vision->ready)
        {
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_STATE, "视觉模块未就绪");
        }

        *out_count = 0;
        vision->vsHAL_Vision_SetOk();
        vsHAL_Vision_FillInput(vision, bgr, width, height);

        if (vision->api.InterpreterInvoke(vision->interpreter) != kTfLiteOk)
        {
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "TfLiteInterpreterInvoke 失败");
        }

        const TfLiteTensor* output = vision->api.InterpreterGetOutputTensor(vision->interpreter, 0);
        const auto& api = vision->api;
        if (!output || !api.TensorData(output) || api.TensorByteSize(output) != vision->output_bytes ||
            api.TensorType(output) != (vision->output_int8 ? kTfLiteInt8 : kTfLiteFloat32) ||
            api.TensorNumDims(output) != vision->output_rank)
            return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "推理后输出张量与初始化时不一致");
        const int32_t dims = vision->output_rank;
        for (int32_t i = 0; i < dims; ++i)
            if (api.TensorDim(output, i) != vision->output_dims[i])
                return vision->u8sHAL_Vision_SetError(SONETTE_ERR_IO, "不支持动态变化的输出形状");

        int32_t decode_code = SONETTE_OK;
        if (dims == 2)
        {
            decode_code = u8sHAL_Vision_DecodeFlat(vision, out_boxes, max_boxes, out_count);
        }
        else if (dims == 3)
        {
            decode_code = u8sHAL_Vision_DecodeYolo(vision, out_boxes, max_boxes, out_count);
        }
        else
        {
            return vision->u8sHAL_Vision_SetError(
                SONETTE_ERR_IO, "不支持的输出张量维数: " + std::to_string(dims));
        }

        if (decode_code != SONETTE_OK || *out_count <= 0)
        {
            return decode_code;
        }

        /* 模型输出是在输入张量坐标系(如 320x320)里, 换算回调用方给的帧坐标系 ——
         * 与 Sonette 的 Detector.detect 里 scale_x/scale_y 的语义一致。
         * 换算放在 HAL 里, 上层就永远不用自己乘比例。 */
        const float scale_x = static_cast<float>(width) / static_cast<float>(vision->input_width);
        const float scale_y = static_cast<float>(height) / static_cast<float>(vision->input_height);
        if (scale_x != 1.0f || scale_y != 1.0f)
        {
            for (int32_t i = 0; i < *out_count; ++i)
            {
                out_boxes[i * 6 + 0] *= scale_x;
                out_boxes[i * 6 + 1] *= scale_y;
                out_boxes[i * 6 + 2] *= scale_x;
                out_boxes[i * 6 + 3] *= scale_y;
            }
        }
        return SONETTE_OK;
    }
}   /* namespace sonette::internal */
