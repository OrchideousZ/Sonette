/*********************************************************************************
 * File     : capture_state.h
 * Brief    : 每个控制器独占的截图缓存和通道状态
 * Language : CPP
 * Model    : Sonette-HAL
 * Version  : Ver0.00
 * Author   : Orchideous
 * Date     : 26/12/29
*********************************************************************************/
#ifndef __SONETTE_HAL_CAPTURE_CAPTURE_STATE_H__
#define __SONETTE_HAL_CAPTURE_CAPTURE_STATE_H__

/*************************************include************************************/
/* Standard */
#include <cstdint>
#include <memory>
#include <vector>
/* User */
#include "sonette/device.h"


/************************************functions***********************************/
namespace sonette::internal
{
    struct NemuSession;

    /***********************************************************
    * Function  : vsHAL_Nemu_Destroy(NemuSession* session)
    * comment   : 断开 IPC 并释放 SDK
    * input     : session-独占会话指针
    * output    : null
    ***********************************************************/
    void vsHAL_Nemu_Destroy(NemuSession* session);

    struct CaptureState
    {
        int32_t method = SONETTE_CAPTURE_AUTO;
        int32_t active_method = SONETTE_CAPTURE_PNG;
        bool resolved = false;
        int32_t cost_ms = 0;
        std::vector<uint8_t> bgr;  /* 连续 BGR24，每行 width * 3 字节 */
        int32_t width = 0;
        int32_t height = 0;
        std::unique_ptr<NemuSession, decltype(&vsHAL_Nemu_Destroy)> nemu{nullptr, vsHAL_Nemu_Destroy};
    };
}   /* namespace sonette::internal */

#endif /* __SONETTE_HAL_CAPTURE_CAPTURE_STATE_H__ */
/* end of file "capture_state.h" */