#pragma once
#include <cstdint>

struct SonetteInput;

namespace sonette::internal
{
    int32_t CaptureNemu(SonetteInput* input);
    void CloseNemu(SonetteInput* input);
}
