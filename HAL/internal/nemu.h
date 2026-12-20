#pragma once

struct SonetteInput;

namespace sonette::internal
{
    int CaptureNemu(SonetteInput* input);
    void CloseNemu(SonetteInput* input);
}
