#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "RifeDirectML.h"
#include "alvr_server/openvr_driver_wrap.h"

#include <cstdint>
#include <d3d11.h>
#include <string>

namespace alvr_rife {

struct RifeFrameGenConfig {
    int multiplier = 2;          // 2 = x2 (half rate), 3 = x3 (third rate)
    float neuralScale = 0.5f;    // fraction of eye resolution for RIFE 4.4
    float stillDiff = 0.02f;     // still-pixel color agreement gate
    float stillPx = 1.0f;        // still-pixel motion threshold (full-res px)
    float copyDeg = 0.02f;       // skip resampling real frame if head moved less than this
    std::wstring weightsPath;
};

struct RifeFrameGenStats {
    uint64_t ingests = 0;
    uint64_t synths = 0;
    uint64_t reals = 0;
    uint64_t copies = 0;
    uint64_t errors = 0;
    RifeDirectMLStats rife;
};

// Full-resolution VR-aware RIFE 4.4 frame generator for ALVR Windows (D3D11 + DirectML).
// Operates on ALVR's pre-FFR side-by-side stereo composition texture:
//   1. Ingests rendered frame B + its HMD orientation.
//   2. Rotates previous frame A into B's camera before RIFE 4.4 (removes head turns).
//   3. Runs RifeDirectML at half-res (batch=1 per eye) to produce flow & blend mask.
//   4. Synthesizes full-res S(A, B, t) or re-stamps real frame B rotated to the newest
//      head tracking orientation using Catmull-Rom sampling + still gate.
class RifeFrameGen {
public:
    RifeFrameGen();
    ~RifeFrameGen();

    RifeFrameGen(const RifeFrameGen&) = delete;
    RifeFrameGen& operator=(const RifeFrameGen&) = delete;

    bool Init(
        ID3D11Device* device,
        ID3D11DeviceContext* context,
        int sbsWidth,
        int sbsHeight,
        DXGI_FORMAT format,
        const RifeFrameGenConfig& config,
        std::string& outError
    );

    void Shutdown();
    bool IsReady() const { return m_ready; }
    bool HasPair() const { return m_have >= 2; }
    bool HasFrame() const { return m_have >= 1; }

    // Copies the newly rendered side-by-side stereo composition texture into history.
    // qRender: HMD orientation (x, y, z, w) that this frame was rendered with.
    // viewProj: ALVR left/right eye projection tangent bounds.
    bool Ingest(
        ID3D11Texture2D* srcComposition,
        const float qRender[4],
        const vr::HmdRect2_t viewProj[2],
        std::string& outError
    );

    // Renders either:
    //   synthetic == true:  interpolated frame S(prev, cur, t) rotated to qOut
    //   synthetic == false: newest real frame cur rotated to qOut (exact copy if angle < copyDeg)
    // Writes directly into dstComposition (same size & format as Init).
    bool Render(
        bool synthetic,
        float t,
        const float qOut[4],
        const vr::HmdRect2_t viewProj[2],
        ID3D11Texture2D* dstComposition,
        ID3D11RenderTargetView* dstRtv,
        std::string& outError
    );

    void ResetHistory();
    bool WaitIdle();
    RifeFrameGenStats Stats() const;

private:
    struct Impl;
    Impl* m = nullptr;
    bool m_ready = false;
    int m_have = 0;
};

} // namespace alvr_rife
