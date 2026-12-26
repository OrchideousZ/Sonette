/*********************************************************************************
 * File:    device_api.cpp
 * Brief:   控制器生命周期、属性与应用管理接口
 * Language:CPP
 * Model:   Sonette
 * Version: Ver0.00
*********************************************************************************/
/*************************************include************************************/
/* Standard */
#include <cstdint>
/* User */
#include "sonette/device.h"
#include "device/controller.h"
#include "device/application.h"

/********************************global interface********************************/
using sonette::internal::psHAL_Device_Create;
using sonette::internal::s32sHAL_Device_IsAppForeground;
using sonette::internal::s32sHAL_Device_IsAppRunning;
using sonette::internal::s32sHAL_Device_LaunchApp;
using sonette::internal::s32sHAL_Device_WithReady;
using sonette::internal::vsHAL_Device_Destroy;

extern "C"
{
    /***********************************************************
    * Function:    strgHAL_Device_GetSonetteVersion(void)
    * comment:     版本号, 用于构建链验收与启动自检
    * input:       无
    * output:      "主.次" 形式的版本字符串, 如 "0.00"
    ***********************************************************/
    SONETTE_API const char* strgHAL_Device_GetSonetteVersion(void)
    {
        return "0.00";
    }   /* end of function "strgHAL_Device_GetSonetteVersion" */

    /***********************************************************
    * Function:    pgHAL_Create_Controller(const char* serial, const char* adb_path)
    * comment:     创建控制器并连接设备(定位 adb → 选设备 → 查分辨率 → 起常驻 shell)
    * input:       serial-设备序列号，空时选择首台在线设备，adb_path-ADB 路径，空时自动探测
    * output:      控制器句柄，内存不足返回 NULL，其他初始化失败可查询状态码
    ***********************************************************/
    SONETTE_API SonetteHandle pgHAL_Create_Controller(const char* serial, const char* adb_path)
    {
        return psHAL_Device_Create(serial, adb_path);
    }   /* end of function "pgHAL_Create_Controller" */

    /***********************************************************
    * Function:    vgHAL_Destroy_Controller(SonetteHandle handle)
    * comment:     释放控制器、常驻 shell 和 MuMu IPC 连接
    * input:       handle-控制器句柄
    * output:      无
    ***********************************************************/
    SONETTE_API void vgHAL_Destroy_Controller(SonetteHandle handle)
    {
        vsHAL_Device_Destroy(handle);
    }   /* end of function "vgHAL_Destroy_Controller" */

    /***********************************************************
    * Function:    s32gHAL_Device_GetLastStatus(SonetteHandle handle)
    * comment:     最近一次操作的状态码
    * input:       handle-控制器句柄
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_GetLastStatus(SonetteHandle handle)
    {
        auto* input = handle;
        return input != nullptr ? input->status : SONETTE_ERR_INVALID_ARG;
    }   /* end of function "s32gHAL_Device_GetLastStatus" */

    /***********************************************************
    * Function:    strgHAL_Device_GetLastError(SonetteHandle handle)
    * comment:     最近一次错误的描述(下次操作前有效)
    * input:       handle-控制器句柄
    * output:      UTF-8 字符串
    ***********************************************************/
    SONETTE_API const char* strgHAL_Device_GetLastError(SonetteHandle handle)
    {
        auto* input = handle;
        return input != nullptr ? input->error.c_str() : "";
    }   /* end of function "strgHAL_Device_GetLastError" */

    /***********************************************************
    * Function:    strgHAL_Device_GetSerial(SonetteHandle handle)
    * comment:     实际生效的序列号(自动选择后会被填上)
    * input:       handle-控制器句柄
    * output:      UTF-8 字符串
    ***********************************************************/
    SONETTE_API const char* strgHAL_Device_GetSerial(SonetteHandle handle)
    {
        auto* input = handle;
        return input != nullptr ? input->adb.serial.c_str() : "";
    }   /* end of function "strgHAL_Device_GetSerial" */

    /***********************************************************
    * Function:    s32gHAL_Device_GetWidth(SonetteHandle handle)
    * comment:     设备宽度，截图后以实际帧尺寸为准
    * input:       handle-控制器句柄
    * output:      像素宽度
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_GetWidth(SonetteHandle handle)
    {
        auto* input = handle;
        return input != nullptr ? input->device_width : 0;
    }   /* end of function "s32gHAL_Device_GetWidth" */

    /***********************************************************
    * Function:    s32gHAL_Device_GetHeight(SonetteHandle handle)
    * comment:     设备高度，截图后以实际帧尺寸为准
    * input:       handle-控制器句柄
    * output:      像素高度
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_GetHeight(SonetteHandle handle)
    {
        auto* input = handle;
        return input != nullptr ? input->device_height : 0;
    }   /* end of function "s32gHAL_Device_GetHeight" */

    /***********************************************************
    * Function:    s32gHAL_Device_SetSize(SonetteHandle handle, int32_t width, int32_t height)
    * comment:     覆盖设备分辨率(默认自动探测)
    * input:       handle-控制器句柄，width-宽度，height-高度
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_SetSize(
        SonetteHandle handle,
        int32_t width, int32_t height)
    {
        auto* input = handle;
        if (input == nullptr || width <= 0 || height <= 0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->device_width = width;
        input->device_height = height;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32gHAL_Device_SetSize" */

    /***********************************************************
    * Function:    s32gHAL_Device_SetReference(SonetteHandle handle, int32_t width, int32_t height)
    * comment:     设置参考坐标系, 默认 1920x1080
    * input:       handle-控制器句柄，width-宽度，height-高度
    * output:      SonetteStatus
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_SetReference(
        SonetteHandle handle,
        int32_t width, int32_t height)
    {
        auto* input = handle;
        if (input == nullptr || width <= 0 || height <= 0)
        {
            return SONETTE_ERR_INVALID_ARG;
        }
        std::lock_guard<std::mutex> lock(input->mutex);
        input->reference_width = width;
        input->reference_height = height;
        input->vsHAL_Device_SetOk();
        return SONETTE_OK;
    }   /* end of function "s32gHAL_Device_SetReference" */

    /***********************************************************
    * Function:    s32gHAL_Device_IsAppRunning(SonetteHandle handle, const char* package)
    * comment:     判断指定包名的进程是否在跑(走 pidof, 不需要设备端 grep)
    * input:       handle-控制器句柄，package-应用包名
    * output:      1 在运行 / 0 没运行 / 负数为错误码
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_IsAppRunning(SonetteHandle handle, const char* package)
    {
        return s32sHAL_Device_WithReady(handle, [=](SonetteInput* input) {
            return s32sHAL_Device_IsAppRunning(input, package);
        });
    }   /* end of function "s32gHAL_Device_IsAppRunning" */

    /***********************************************************
    * Function:    s32gHAL_Device_IsAppForeground(SonetteHandle handle, const char* package)
    * comment:     判断目标包名是否在前台(解析 dumpsys window 的 mCurrentFocus)
    * input:       handle-控制器句柄，package-应用包名
    * output:      1 在前台 / 0 不在前台 / 负数为错误码
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_IsAppForeground(SonetteHandle handle, const char* package)
    {
        return s32sHAL_Device_WithReady(handle, [=](SonetteInput* input) {
            return s32sHAL_Device_IsAppForeground(input, package);
        });
    }   /* end of function "s32gHAL_Device_IsAppForeground" */

    /***********************************************************
    * Function:    s32gHAL_Device_LaunchApp(SonetteHandle handle, const char* package)
    * comment:     拉起应用(monkey LAUNCHER); 已在运行时相当于切到前台
    * input:       handle-控制器句柄，package-应用包名
    * output:      SONETTE_OK 表示命令成功，负值表示失败
    ***********************************************************/
    SONETTE_API int32_t s32gHAL_Device_LaunchApp(SonetteHandle handle, const char* package)
    {
        return s32sHAL_Device_WithReady(handle, [=](SonetteInput* input) {
            return s32sHAL_Device_LaunchApp(input, package);
        });
    }   /* end of function "s32gHAL_Device_LaunchApp" */
}   /* extern "C" */
