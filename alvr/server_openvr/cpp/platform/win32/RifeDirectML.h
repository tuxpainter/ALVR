#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <cstdint>
#include <d3d11.h>
#include <string>

namespace alvr_rife {

struct RifeDirectMLStats {
    uint64_t runs = 0;
    uint64_t failures = 0;
    float lastGpuMs = 0.0f;
    float avgGpuMs = 0.0f;
    char info[256] = "";
};

// Native Windows DirectML RIFE (Practical-RIFE v4.26 / v4.25 / v4.25-lite / v4.22-lite)
// motion & blend field estimator.
// Uses Windows 11's built-in DirectML.dll + D3D12 on the same DXGI adapter as
// ALVR's D3D11 device, with zero-copy shared Texture2D + Fence interop.
class RifeDirectML {
public:
    RifeDirectML();
    ~RifeDirectML();

    RifeDirectML(const RifeDirectML&) = delete;
    RifeDirectML& operator=(const RifeDirectML&) = delete;

    // Initializes D3D12 + DirectML on d3d11Device's adapter for stereo eyes of
    // (eyeWidth x eyeHeight) scaled by neuralScale (padded to model alignPx, e.g. 64 for RIFE 4.26).
    bool Init(
        ID3D11Device* d3d11Device,
        ID3D11DeviceContext* d3d11Context,
        int eyeWidth,
        int eyeHeight,
        float neuralScale,
        const wchar_t* weightsPath,
        std::string& outError
    );

    void Shutdown();

    bool IsReady() const { return m_ready; }

    // D3D11 views of the shared input/output Texture2D resources (width = 2 * PadW, height = PadH).
    // Left eye occupies [0, PadW), right eye occupies [PadW, 2 * PadW).
    // Img0 / Img1: DXGI_FORMAT_R16G16B16A16_FLOAT (written by D3D11 CSPrep).
    // Flow: DXGI_FORMAT_R32G32B32A32_FLOAT (xy = flow to img0, zw = flow to img1, in network px).
    // Mask: DXGI_FORMAT_R32_FLOAT (logit of img0 weight).
    ID3D11UnorderedAccessView* Img0Uav() const;
    ID3D11UnorderedAccessView* Img1Uav() const;
    ID3D11ShaderResourceView* FlowSrv() const;
    ID3D11ShaderResourceView* MaskSrv() const;

    // Runs RIFE 4.4 on the GPU for both eyes at interpolation fraction t (e.g. 0.5, 1/3, 2/3).
    // Assumes caller has already dispatched D3D11 writes to Img0Uav/Img1Uav.
    // Synchronizes D3D11 -> D3D12 -> D3D11 purely on the GPU via shared fences.
    bool Run(float t, std::string& outError);

    // Optional synchronous GPU wait (used by standalone benchmark/verification tests).
    bool WaitIdle();

    int NetWidth() const { return m_netW; }
    int NetHeight() const { return m_netH; }
    int PadWidth() const { return m_padW; }
    int PadHeight() const { return m_padH; }

    const RifeDirectMLStats& Stats() const { return m_stats; }

private:
    struct Impl;
    Impl* m = nullptr;
    bool m_ready = false;
    int m_netW = 0;
    int m_netH = 0;
    int m_padW = 0;
    int m_padH = 0;
    RifeDirectMLStats m_stats;
};

} // namespace alvr_rife
