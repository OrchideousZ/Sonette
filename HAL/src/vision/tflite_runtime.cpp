/*********************************************************************************
 * File:    tflite_runtime.cpp
 * Brief:   TFLite 动态加载、模型校验与推理调度
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <windows.h>
/* User */
#include "common/text.h"
#include "vision/vision.h"

/********************************static functions********************************/
namespace
{
    constexpr int32_t s32sHAL_Vision_DefaultThreads = 4;

    /***********************************************************
    * Function:    bsHAL_Vision_Resolve(HMODULE library, const char* name, Function* out)
    * comment:     解析一个导出函数; 不存在则返回 false
    * input:       library-模块句柄，name-导出名称，out-函数地址输出指针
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
    }   /* end of function "bsHAL_Vision_Resolve" */

    /***********************************************************
    * Function:    bsHAL_Vision_ReadFile(const char* path, std::vector<char>* out)
    * comment:     按 UTF-8 路径读整个文件(内部走宽字符 API, 支持中文目录)
    * input:       path-文件路径，out-字节数组输出指针
    * output:      true 表示读取成功
    ***********************************************************/
    bool bsHAL_Vision_ReadFile(const char* path, std::vector<char>* out)
    {
        if (path == nullptr || out == nullptr)
        {
            return false;
        }
        const std::wstring wide_path = sonette::internal::strsHAL_Text_Utf8ToWide(path);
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
    }   /* end of function "bsHAL_Vision_ReadFile" */
}   /* namespace */

/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function:    bsHAL_Vision_LoadTflite(TfliteApi* api)
    * comment:     打开 tensorflowlite_c.dll 并解析全部需要的函数
    * input:       api-函数表输出指针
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
    }   /* end of function "bsHAL_Vision_LoadTflite" */

    /***********************************************************
    * Function:    vsHAL_Vision_FreeTflite(TfliteApi* api)
    * comment:     释放 TFLite 动态库句柄
    * input:       api-待清空的函数表指针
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
    }   /* end of function "vsHAL_Vision_FreeTflite" */

    /***********************************************************
    * Function:    bsHAL_Vision_LoadLabels(const char* path, std::vector<std::string>* out)
    * comment:     逐行读类别名; 忽略空行和以 # 开头的注释行
    * input:       path-标签文件路径，out-类别名列表输出指针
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
    }   /* end of function "bsHAL_Vision_LoadLabels" */

    /***********************************************************
    * Function:    s32sHAL_Vision_InitModel(SonetteVision* vision, const char* model_path)
    * comment:     读模型 → 建解释器 → 分配张量 → 记录输入输出类型与量化参数
    * input:       vision-视觉句柄，model_path-模型文件路径
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Vision_InitModel(SonetteVision* vision, const char* model_path)
    {
        if (!bsHAL_Vision_ReadFile(model_path, &vision->model_buffer))
        {
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, std::string("读取模型失败: ") + (model_path ? model_path : "(null)"));
        }

        vision->model = vision->api.ModelCreate(vision->model_buffer.data(), vision->model_buffer.size());
        if (vision->model == nullptr)
        {
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "TfLiteModelCreate 失败(模型格式不对?)");
        }

        vision->options = vision->api.InterpreterOptionsCreate();
        if (vision->options == nullptr)
        {
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "TfLiteInterpreterOptionsCreate 失败");
        }
        vision->api.InterpreterOptionsSetNumThreads(vision->options, s32sHAL_Vision_DefaultThreads);

        vision->interpreter = vision->api.InterpreterCreate(vision->model, vision->options);
        if (vision->interpreter == nullptr)
        {
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "TfLiteInterpreterCreate 失败");
        }

        if (vision->api.InterpreterAllocateTensors(vision->interpreter) != kTfLiteOk)
        {
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "TfLiteInterpreterAllocateTensors 失败");
        }

        const auto& api = vision->api;
        auto reject = [vision](const std::string& reason) {
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "模型不兼容: " + reason);
        };
        if (api.InterpreterGetInputTensorCount(vision->interpreter) != 1 ||
            api.InterpreterGetOutputTensorCount(vision->interpreter) != 1)
            return reject("需要单输入和单输出");

        /* INT8 权重量化允许 Float32 边界，仅按运行时报告的类型访问内存。 */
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
    }   /* end of function "s32sHAL_Vision_InitModel" */

    /***********************************************************
    * Function:    s32sHAL_Vision_Detect(SonetteVision* vision, const uint8_t* bgr,
    *                                   int32_t width, int32_t height, float* out_boxes,
    *                                   int32_t max_boxes, int32_t* out_count)
    * comment:     预处理 → 推理 → 按输出维度分流解析
    * input:       vision-视觉句柄，bgr-原图指针，width-原图宽度，height-原图高度，out_boxes-检测框输出缓冲区，max_boxes-可容纳框数，out_count-实际框数输出指针
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Vision_Detect(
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
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_STATE, "视觉模块未就绪");
        }

        *out_count = 0;
        vision->vsHAL_Vision_SetOk();
        const auto transform = esHAL_Vision_FillInput(vision, bgr, width, height);

        if (vision->api.InterpreterInvoke(vision->interpreter) != kTfLiteOk)
        {
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "TfLiteInterpreterInvoke 失败");
        }

        const TfLiteTensor* output = vision->api.InterpreterGetOutputTensor(vision->interpreter, 0);
        const auto& api = vision->api;
        if (!output || !api.TensorData(output) || api.TensorByteSize(output) != vision->output_bytes ||
            api.TensorType(output) != (vision->output_int8 ? kTfLiteInt8 : kTfLiteFloat32) ||
            api.TensorNumDims(output) != vision->output_rank)
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "推理后输出张量与初始化时不一致");
        const int32_t dims = vision->output_rank;
        for (int32_t i = 0; i < dims; ++i)
            if (api.TensorDim(output, i) != vision->output_dims[i])
                return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "不支持动态变化的输出形状");

        int32_t decode_code = SONETTE_OK;
        if (dims == 2)
        {
            decode_code = s32sHAL_Vision_DecodeFlat(vision, out_boxes, max_boxes, out_count);
        }
        else if (dims == 3)
        {
            decode_code = s32sHAL_Vision_DecodeYolo(vision, out_boxes, max_boxes, out_count);
        }
        else
        {
            return vision->s32sHAL_Vision_SetError(
                SONETTE_ERR_IO, "不支持的输出张量维数: " + std::to_string(dims));
        }

        if (decode_code != SONETTE_OK || *out_count <= 0)
        {
            return decode_code;
        }

        /* 消除本帧实际补边，按有效区域还原原图坐标。纯灰边框裁剪后为空，原地剔除。 */
        int32_t kept = 0;
        for (int32_t i = 0; i < *out_count; ++i)
        {
            const float* box = out_boxes + i * 6;
            const float x1 = std::clamp((box[0] - transform.left) * transform.scale_x, 0.0f, static_cast<float>(width));
            const float y1 = std::clamp((box[1] - transform.top) * transform.scale_y, 0.0f, static_cast<float>(height));
            const float x2 = std::clamp((box[2] - transform.left) * transform.scale_x, 0.0f, static_cast<float>(width));
            const float y2 = std::clamp((box[3] - transform.top) * transform.scale_y, 0.0f, static_cast<float>(height));
            if (x1 < x2 && y1 < y2)
            {
                float* dst = out_boxes + kept * 6;
                dst[0] = x1;
                dst[1] = y1;
                dst[2] = x2;
                dst[3] = y2;
                dst[4] = box[4];
                dst[5] = box[5];
                ++kept;
            }
        }
        *out_count = kept;
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Vision_Detect" */
}   /* namespace sonette::internal */
