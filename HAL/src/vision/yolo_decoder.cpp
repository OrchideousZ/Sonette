/*********************************************************************************
 * File:    yolo_decoder.cpp
 * Brief:   检测张量反量化、输出布局解析与同类框抑制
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
#include <vector>
/* User */
#include "vision/vision.h"

/********************************static functions********************************/
namespace
{
    /***********************************************************
    * Function:    fsHAL_Vision_Dequantize(int8_t value, float scale, int32_t zero)
    * comment:     int8 反量化为 float
    * input:       value-量化值，scale-量化步长，zero-零点
    * output:      反量化后的 float
    ***********************************************************/
    float fsHAL_Vision_Dequantize(int8_t value, float scale, int32_t zero)
    {
        return (static_cast<float>(value) - static_cast<float>(zero)) * scale;
    }   /* end of function "fsHAL_Vision_Dequantize" */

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
    * Function:    fsHAL_Vision_Iou(const DetectionBox& a, const DetectionBox& b)
    * comment:     计算两个框的交并比
    * input:       a-检测框甲，b-检测框乙
    * output:      0~1 的 IoU
    ***********************************************************/
    float fsHAL_Vision_Iou(const DetectionBox& a, const DetectionBox& b)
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
    }   /* end of function "fsHAL_Vision_Iou" */

    /***********************************************************
    * Function:    vsHAL_Vision_NonMaxSuppression(std::vector<DetectionBox>* boxes, float iou_threshold)
    * comment:     按置信度降序, 同类且 IoU 超阈值的框被抑制
    * input:       boxes-原地过滤的候选框列表指针，iou_threshold-交并比阈值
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
                if (fsHAL_Vision_Iou(list[i], list[j]) > iou_threshold)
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
    }   /* end of function "vsHAL_Vision_NonMaxSuppression" */
}   /* namespace */

/********************************global interface********************************/
namespace sonette::internal
{
    /***********************************************************
    * Function:    s32sHAL_Vision_DecodeFlat(SonetteVision* vision, float* out_boxes,
    *                                       int32_t max_boxes, int32_t* out_count)
    * comment:     解析 (N,6) 形状的输出(部分导出的模型直接给 [x1,y1,x2,y2,conf,cls])
    * input:       vision-视觉句柄，out_boxes-检测框输出缓冲区，max_boxes-可容纳框数，out_count-实际框数输出指针
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Vision_DecodeFlat(
        SonetteVision* vision, float* out_boxes, int32_t max_boxes, int32_t* out_count)
    {
        const TfLiteTensor* output =
            vision->api.InterpreterGetOutputTensor(vision->interpreter, 0);
        const int32_t rows = vision->api.TensorDim(output, 0);
        const int32_t cols = vision->api.TensorDim(output, 1);
        if (cols < 6)
        {
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "输出张量列数不足 6, 无法解析");
        }

        int32_t count = 0;
        if (vision->api.TensorType(output) == kTfLiteInt8)
        {
            const auto* data = static_cast<const int8_t*>(vision->api.TensorData(output));
            for (int32_t i = 0; i < rows && count < max_boxes; ++i)
            {
                const float conf = fsHAL_Vision_Dequantize(
                    data[i * cols + 4], vision->output_scale, vision->output_zero);
                if (conf < vision->conf_threshold)
                {
                    continue;
                }
                for (int32_t j = 0; j < 6; ++j)
                {
                    out_boxes[count * 6 + j] = fsHAL_Vision_Dequantize(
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
                return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "输出类别索引与标签不匹配");
        }
        *out_count = count;
        return SONETTE_OK;
    }   /* end of function "s32sHAL_Vision_DecodeFlat" */

    /***********************************************************
    * Function:    s32sHAL_Vision_DecodeYolo(SonetteVision* vision, float* out_boxes,
    *                                       int32_t max_boxes, int32_t* out_count)
    * comment:     解析 (1, 4+C, N) 形状的 YOLO 原生输出: 取最大类别分 → 置信度过滤 → NMS
    * input:       vision-视觉句柄，out_boxes-检测框输出缓冲区，max_boxes-可容纳框数，out_count-实际框数输出指针
    * output:      SONETTE_OK 或错误码
    ***********************************************************/
    int32_t s32sHAL_Vision_DecodeYolo(
        SonetteVision* vision, float* out_boxes, int32_t max_boxes, int32_t* out_count)
    {
        const TfLiteTensor* output =
            vision->api.InterpreterGetOutputTensor(vision->interpreter, 0);
        const int32_t features = vision->api.TensorDim(output, 1);
        const int32_t proposals = vision->api.TensorDim(output, 2);
        const int32_t classes = features - 4;
        if (classes <= 0 || proposals <= 0)
        {
            return vision->s32sHAL_Vision_SetError(SONETTE_ERR_IO, "输出张量形状异常");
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
                    fsHAL_Vision_Dequantize(quantized[i], vision->output_scale, vision->output_zero);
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
    }   /* end of function "s32sHAL_Vision_DecodeYolo" */
}   /* namespace sonette::internal */
