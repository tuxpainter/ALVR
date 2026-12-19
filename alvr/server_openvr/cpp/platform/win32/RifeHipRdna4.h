#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "RifeDirectML.h"
#include <d3d11.h>
#include <string>

namespace alvr_rife {

// Native AMD RDNA 4 (gfx1200 = RX 9060 XT, gfx1201 = RX 9070 / RX 9070 XT / Radeon AI PRO R9700)
// RIFE 4.26 backend using stock Windows Adrenalin amdhip64_7.dll + custom Wave32 FP8/FP16 WMMA
// kernels + single HIP Graph replay + zero-copy D3D11/D3D12 fence & buffer interop.
class RifeHipRdna4 {
public:
    RifeHipRdna4();
    ~RifeHipRdna4();

    RifeHipRdna4(const RifeHipRdna4&) = delete;
    RifeHipRdna4& operator=(const RifeHipRdna4&) = delete;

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

    ID3D11UnorderedAccessView* Img0Uav() const;
    ID3D11UnorderedAccessView* Img1Uav() const;
    ID3D11ShaderResourceView* FlowSrv() const;
    ID3D11ShaderResourceView* MaskSrv() const;

    bool Run(float t, std::string& outError);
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
