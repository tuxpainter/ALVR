#include "RifeFrameGen.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace alvr_rife {
namespace {

using Microsoft::WRL::ComPtr;

// Normalize quaternion (x, y, z, w); fallback to identity if degenerate.
void normQuat(const float in[4], float out[4]) {
    const double n = std::sqrt(
        static_cast<double>(in[0]) * in[0] + static_cast<double>(in[1]) * in[1]
        + static_cast<double>(in[2]) * in[2] + static_cast<double>(in[3]) * in[3]
    );
    if (n < 1e-6) {
        out[0] = out[1] = out[2] = 0.0f;
        out[3] = 1.0f;
        return;
    }
    const double inv = 1.0 / n;
    for (int i = 0; i < 4; ++i) out[i] = static_cast<float>(in[i] * inv);
}

// Row-major 3x3 rotation matrix from unit quaternion (x, y, z, w).
void quatToMatRow(const float q[4], double m[9]) {
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double xx = x * x, yy = y * y, zz = z * z;
    const double xy = x * y, xz = x * z, yz = y * z;
    const double wx = w * x, wy = w * y, wz = w * z;
    m[0] = 1.0 - 2.0 * (yy + zz); m[1] = 2.0 * (xy - wz);       m[2] = 2.0 * (xz + wy);
    m[3] = 2.0 * (xy + wz);       m[4] = 1.0 - 2.0 * (xx + zz); m[5] = 2.0 * (yz - wx);
    m[6] = 2.0 * (xz - wy);       m[7] = 2.0 * (yz + wx);       m[8] = 1.0 - 2.0 * (xx + yy);
}

// Computes R_dst^T * R_src (rotates a camera-space ray from src into dst).
void relRotRows(const float qDst[4], const float qSrc[4], float rA[4], float rB[4], float rC[4]) {
    double d[9], s[9];
    quatToMatRow(qDst, d);
    quatToMatRow(qSrc, s);
    auto entry = [&](int row, int col) -> float {
        return static_cast<float>(d[0 * 3 + row] * s[0 * 3 + col]
                                  + d[1 * 3 + row] * s[1 * 3 + col]
                                  + d[2 * 3 + row] * s[2 * 3 + col]);
    };
    rA[0] = entry(0, 0); rA[1] = entry(0, 1); rA[2] = entry(0, 2); rA[3] = 0.0f;
    rB[0] = entry(1, 0); rB[1] = entry(1, 1); rB[2] = entry(1, 2); rB[3] = 0.0f;
    rC[0] = entry(2, 0); rC[1] = entry(2, 1); rC[2] = entry(2, 2); rC[3] = 0.0f;
}

float quatAngleDeg(const float a[4], const float b[4]) {
    double dot = std::fabs(
        static_cast<double>(a[0]) * b[0] + static_cast<double>(a[1]) * b[1]
        + static_cast<double>(a[2]) * b[2] + static_cast<double>(a[3]) * b[3]
    );
    dot = std::min(1.0, dot);
    return static_cast<float>(2.0 * std::acos(dot) * (180.0 / 3.14159265358979323846));
}

void extractEyeTangents(const vr::HmdRect2_t viewProj[2], float tanE[2][4]) {
    for (int e = 0; e < 2; ++e) {
        // ALVR fov_to_tangents: vTopLeft = (tan(left), tan(down)), vBottomRight = (tan(right), tan(up))
        float l = std::fabs(viewProj[e].vTopLeft.v[0]);
        float r = std::fabs(viewProj[e].vBottomRight.v[0]);
        float u = std::fabs(viewProj[e].vBottomRight.v[1]);
        float d = std::fabs(viewProj[e].vTopLeft.v[1]);
        if (l < 0.05f || r < 0.05f || u < 0.05f || d < 0.05f) {
            l = r = u = d = 1.0f;
        }
        tanE[e][0] = l;
        tanE[e][1] = r;
        tanE[e][2] = u;
        tanE[e][3] = d;
    }
}

// D3D11 CSPrep: rotates prev into cur's camera (filling uncovered edges with cur so head turns
// never create false black-edge motion), downscales to NetW x NetH, pads to PadW x PadH, and
// writes side-by-side stereo R16G16B16A16_FLOAT textures shared with D3D12/DirectML.
const char* kPrepHlsl = R"(
cbuffer PrepCb : register(b0) {
    float4 rA;
    float4 rB;
    float4 rC;
    float4 tanE[2];
    float4 dims; // netW, netH, padW, padH
};

Texture2D curTex : register(t0);
Texture2D prevTex : register(t1);
SamplerState smp : register(s0);

RWTexture2D<float4> outImg0 : register(u0);
RWTexture2D<float4> outImg1 : register(u1);

[numthreads(8, 8, 1)]
void CSPrep(uint3 id : SV_DispatchThreadID) {
    uint padW = (uint)dims.z;
    uint padH = (uint)dims.w;
    uint e = id.z;
    if (id.x >= padW || id.y >= padH || e >= 2) return;

    float3 a = 0;
    float3 b = 0;
    if (id.x < (uint)dims.x && id.y < (uint)dims.y) {
        float2 uv = (float2(id.xy) + 0.5) / dims.xy;
        float x0 = (e != 0) ? 0.5 : 0.0;
        b = curTex.SampleLevel(smp, float2(x0 + uv.x * 0.5, uv.y), 0).rgb;
        a = b; // Uncovered edge after head turn falls back to cur (zero motion)

        float4 tn = tanE[e];
        float3 d = float3(lerp(-tn.x, tn.y, uv.x), lerp(tn.z, -tn.w, uv.y), -1.0);
        float3 q = float3(dot(rA.xyz, d), dot(rB.xyz, d), dot(rC.xyz, d));
        if (q.z < -1e-4) {
            float2 tt = q.xy / -q.z;
            float2 up = float2((tt.x + tn.x) / (tn.x + tn.y), (tn.z - tt.y) / (tn.z + tn.w));
            if (all(up >= 0.0) && all(up <= 1.0)) {
                a = prevTex.SampleLevel(smp, float2(x0 + up.x * 0.5, up.y), 0).rgb;
            }
        }
    }

    uint2 dst = uint2(e * padW + id.x, id.y);
    outImg0[dst] = float4(saturate(a), 1.0);
    outImg1[dst] = float4(saturate(b), 1.0);
}
)";

struct PrepCbData {
    float rA[4], rB[4], rC[4];
    float tanE[2][4];
    float dims[4];
};

// D3D11 fullscreen VS + PSOut:
//   - Rotates output pixel ray from newest tracking pose qOut into cur's camera.
//   - For synthetic frames: samples RIFE flow & mask (hardware bilinear on shared Texture2D),
//     samples full-res cur and rotated prev with 5-tap Catmull-Rom, blends with sigmoid(mask),
//     and applies AirFrameXR's still-pixel sharpness gate.
//   - For real frames: samples full-res cur with Catmull-Rom at the rotated coordinate.
const char* kSynthHlsl = R"(
cbuffer SynthCb : register(b0) {
    float4 oA;      // qCur^T * qOut row 0
    float4 oB;      // row 1
    float4 oC;      // row 2
    float4 pA;      // qPrev^T * qCur row 0
    float4 pB;      // row 1
    float4 pC;      // row 2
    float4 tanE[2]; // per-eye {l, r, u, d}
    float4 fullDims; // sbsW, sbsH, eyeW, eyeH
    float4 neurDims; // netW, netH, padW, padH
    float4 params;   // x=synthetic(0/1), y=t, z=stillDiff, w=stillPx
};

Texture2D curTex : register(t0);
Texture2D prevTex : register(t1);
Texture2D<float4> flowTex : register(t2);
Texture2D<float4> maskTex : register(t3);
SamplerState smp : register(s0);

struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut VSFull(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? -3.0 : 1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}

float3 rot3(float4 a, float4 b, float4 c, float3 d) {
    return float3(dot(a.xyz, d), dot(b.xyz, d), dot(c.xyz, d));
}

bool projectEye(float3 q, float4 tn, out float2 uv) {
    if (q.z >= -1e-4) {
        uv = 0;
        return false;
    }
    float2 tt = q.xy / -q.z;
    uv = float2((tt.x + tn.x) / (tn.x + tn.y), (tn.z - tt.y) / (tn.z + tn.w));
    return all(uv >= 0.0) && all(uv <= 1.0);
}

// 5-tap Catmull-Rom within one eye half (keeps sharpness when resampling).
float3 fetchCR(Texture2D tex, float2 eyeUv, uint e) {
    float2 eyeSize = fullDims.zw;
    float2 texPos = eyeUv * eyeSize;
    float2 tc1 = floor(texPos - 0.5) + 0.5;
    float2 f = texPos - tc1;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 offset12 = w2 / max(w12, 1e-5);

    float2 tc0 = clamp(tc1 - 1.0, 0.5, eyeSize - 0.5) / eyeSize;
    float2 tc3 = clamp(tc1 + 2.0, 0.5, eyeSize - 0.5) / eyeSize;
    float2 tc12 = clamp(tc1 + offset12, 0.5, eyeSize - 0.5) / eyeSize;

    float x0 = (e != 0) ? 0.5 : 0.0;
    float2 s0 = float2(x0 + tc12.x * 0.5, tc0.y);
    float2 s1 = float2(x0 + tc0.x * 0.5, tc12.y);
    float2 s2 = float2(x0 + tc12.x * 0.5, tc12.y);
    float2 s3 = float2(x0 + tc3.x * 0.5, tc12.y);
    float2 s4 = float2(x0 + tc12.x * 0.5, tc3.y);

    float3 res = 0;
    float wSum = 0;
    float wt0 = w12.x * w0.y; res += tex.SampleLevel(smp, s0, 0).rgb * wt0; wSum += wt0;
    float wt1 = w0.x * w12.y; res += tex.SampleLevel(smp, s1, 0).rgb * wt1; wSum += wt1;
    float wt2 = w12.x * w12.y; res += tex.SampleLevel(smp, s2, 0).rgb * wt2; wSum += wt2;
    float wt3 = w3.x * w12.y; res += tex.SampleLevel(smp, s3, 0).rgb * wt3; wSum += wt3;
    float wt4 = w12.x * w3.y; res += tex.SampleLevel(smp, s4, 0).rgb * wt4; wSum += wt4;
    return max(res / max(wSum, 1e-5), 0.0);
}

bool samplePrevEye(float2 uvCur, uint e, float4 tn, out float3 color) {
    float3 d = float3(lerp(-tn.x, tn.y, uvCur.x), lerp(tn.z, -tn.w, uvCur.y), -1.0);
    float2 uvPrev;
    if (!projectEye(rot3(pA, pB, pC, d), tn, uvPrev)) {
        color = 0;
        return false;
    }
    color = fetchCR(prevTex, uvPrev, e);
    return true;
}

float maxDiff3(float3 a, float3 b) {
    float3 d = abs(a - b);
    return max(d.r, max(d.g, d.b));
}

float4 PSOut(VSOut i) : SV_Target {
    uint e = (i.uv.x >= 0.5) ? 1u : 0u;
    float2 eyeUv = float2(e != 0 ? (i.uv.x - 0.5) * 2.0 : i.uv.x * 2.0, i.uv.y);
    float4 tn = tanE[e];

    float3 dOut = float3(lerp(-tn.x, tn.y, eyeUv.x), lerp(tn.z, -tn.w, eyeUv.y), -1.0);
    float3 dB = rot3(oA, oB, oC, dOut);
    float2 uvB;
    if (!projectEye(dB, tn, uvB)) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    if (params.x < 0.5) {
        return float4(fetchCR(curTex, uvB, e), 1.0);
    }

    // Sample RIFE flow & mask from shared side-by-side texture (valid region [0, netW/padW]).
    float2 validScale = neurDims.xy / neurDims.zw;
    float2 clampedUv = clamp(uvB, 0.5 / neurDims.xy, 1.0 - 0.5 / neurDims.xy);
    float2 flowUv = float2(((float)e + clampedUv.x * validScale.x) * 0.5, clampedUv.y * validScale.y);
    float4 fl = flowTex.SampleLevel(smp, flowUv, 0);
    float mkLogit = maskTex.SampleLevel(smp, flowUv, 0).x;
    float wA = 1.0 / (1.0 + exp(-clamp(mkLogit, -20.0, 20.0)));

    float2 toUv = 1.0 / neurDims.xy;
    float3 cb = fetchCR(curTex, clamp(uvB + fl.zw * toUv, 0.0, 1.0), e);
    float3 ca;
    float3 col = samplePrevEye(clamp(uvB + fl.xy * toUv, 0.0, 1.0), e, tn, ca) ? lerp(cb, ca, wA) : cb;

    // Still-pixel sharpness gate (preserves stationary text/UI/world detail).
    float pxScale = fullDims.z / neurDims.x;
    [branch]
    if (max(length(fl.xy), length(fl.zw)) * pxScale < params.w) {
        float3 pz;
        if (samplePrevEye(uvB, e, tn, pz)) {
            float3 bz = fetchCR(curTex, uvB, e);
            if (maxDiff3(pz, bz) < params.z) {
                col = lerp(pz, bz, params.y);
            }
        }
    }

    return float4(col, 1.0);
}
)";

struct SynthCbData {
    float oA[4], oB[4], oC[4];
    float pA[4], pB[4], pC[4];
    float tanE[2][4];
    float fullDims[4];
    float neurDims[4];
    float params[4];
};

} // namespace

struct RifeFrameGen::Impl {
    ID3D11Device* dev = nullptr;
    ID3D11DeviceContext* ctx = nullptr;

    int sbsW = 0;
    int sbsH = 0;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    RifeFrameGenConfig cfg;

    RifeDirectML rife;

    ComPtr<ID3D11Texture2D> histTex[2];
    ComPtr<ID3D11ShaderResourceView> histSrv[2];
    float histQuat[2][4] = { { 0, 0, 0, 1 }, { 0, 0, 0, 1 } };
    int curIdx = 0;
    uint64_t pairId = 0;
    uint64_t cachedPairId = 0;
    float cachedT = -1.0f;

    ComPtr<ID3D11ComputeShader> csPrep;
    ComPtr<ID3D11Buffer> prepCb;

    ComPtr<ID3D11VertexShader> vsFull;
    ComPtr<ID3D11PixelShader> psOut;
    ComPtr<ID3D11Buffer> synthCb;
    ComPtr<ID3D11SamplerState> smpLinear;
    ComPtr<ID3D11RasterizerState> rsNoCull;
    ComPtr<ID3D11BlendState> bsOpaque;
    ComPtr<ID3D11DepthStencilState> dssOff;

    RifeFrameGenStats stats;
};

RifeFrameGen::RifeFrameGen()
    : m(new Impl()) { }

RifeFrameGen::~RifeFrameGen() {
    Shutdown();
    delete m;
    m = nullptr;
}

void RifeFrameGen::Shutdown() {
    if (!m) return;
    m->rife.Shutdown();
    for (int i = 0; i < 2; ++i) {
        m->histSrv[i].Reset();
        m->histTex[i].Reset();
    }
    m->csPrep.Reset();
    m->prepCb.Reset();
    m->vsFull.Reset();
    m->psOut.Reset();
    m->synthCb.Reset();
    m->smpLinear.Reset();
    m->rsNoCull.Reset();
    m->bsOpaque.Reset();
    m->dssOff.Reset();
    m_ready = false;
    m_have = 0;
}

bool RifeFrameGen::Init(
    ID3D11Device* device,
    ID3D11DeviceContext* context,
    int sbsWidth,
    int sbsHeight,
    DXGI_FORMAT format,
    const RifeFrameGenConfig& config,
    std::string& outError
) {
    Shutdown();
    if (!device || !context || sbsWidth < 64 || sbsHeight < 32) {
        outError = "Invalid RifeFrameGen Init parameters";
        return false;
    }

    m->dev = device;
    m->ctx = context;
    m->sbsW = sbsWidth;
    m->sbsH = sbsHeight;
    m->format = format;
    m->cfg = config;
    m->stats = {};

    const int eyeW = sbsWidth / 2;
    const int eyeH = sbsHeight;
    if (!m->rife.Init(
            device, context, eyeW, eyeH, config.neuralScale, config.weightsPath.c_str(), outError
        )) {
        return false;
    }

    // Create 2 full-res history textures matching ALVR's composition texture.
    D3D11_TEXTURE2D_DESC td{};
    td.Width = static_cast<UINT>(sbsWidth);
    td.Height = static_cast<UINT>(sbsHeight);
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = format;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    for (int i = 0; i < 2; ++i) {
        HRESULT hr = device->CreateTexture2D(&td, nullptr, &m->histTex[i]);
        if (FAILED(hr)) {
            outError = "Failed to create RifeFrameGen history texture";
            return false;
        }
        hr = device->CreateShaderResourceView(m->histTex[i].Get(), nullptr, &m->histSrv[i]);
        if (FAILED(hr)) {
            outError = "Failed to create RifeFrameGen history SRV";
            return false;
        }
    }

    // Compile CSPrep, VSFull, PSOut.
    auto compileBlob = [&](const char* src, const char* name, const char* entry, const char* target,
                           ComPtr<ID3DBlob>& outBlob) -> bool {
        ComPtr<ID3DBlob> err;
        HRESULT hr = D3DCompile(
            src, std::strlen(src), name, nullptr, nullptr, entry, target, D3DCOMPILE_OPTIMIZATION_LEVEL3, 0,
            &outBlob, &err
        );
        if (FAILED(hr)) {
            outError = err ? std::string(static_cast<const char*>(err->GetBufferPointer()))
                           : std::string("D3DCompile failed for ") + entry;
            return false;
        }
        return true;
    };

    ComPtr<ID3DBlob> blob;
    if (!compileBlob(kPrepHlsl, "rife_prep.hlsl", "CSPrep", "cs_5_0", blob)
        || FAILED(device->CreateComputeShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &m->csPrep))) {
        if (outError.empty()) outError = "CreateComputeShader(CSPrep) failed";
        return false;
    }
    blob.Reset();
    if (!compileBlob(kSynthHlsl, "rife_synth.hlsl", "VSFull", "vs_5_0", blob)
        || FAILED(device->CreateVertexShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &m->vsFull))) {
        if (outError.empty()) outError = "CreateVertexShader(VSFull) failed";
        return false;
    }
    blob.Reset();
    if (!compileBlob(kSynthHlsl, "rife_synth.hlsl", "PSOut", "ps_5_0", blob)
        || FAILED(device->CreatePixelShader(blob->GetBufferPointer(), blob->GetBufferSize(), nullptr, &m->psOut))) {
        if (outError.empty()) outError = "CreatePixelShader(PSOut) failed";
        return false;
    }

    D3D11_BUFFER_DESC cbd{};
    cbd.Usage = D3D11_USAGE_DEFAULT;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbd.ByteWidth = sizeof(PrepCbData);
    if (FAILED(device->CreateBuffer(&cbd, nullptr, &m->prepCb))) {
        outError = "CreateBuffer(prepCb) failed";
        return false;
    }
    cbd.ByteWidth = sizeof(SynthCbData);
    if (FAILED(device->CreateBuffer(&cbd, nullptr, &m->synthCb))) {
        outError = "CreateBuffer(synthCb) failed";
        return false;
    }

    D3D11_SAMPLER_DESC sd{};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    device->CreateSamplerState(&sd, &m->smpLinear);

    D3D11_RASTERIZER_DESC rsd{};
    rsd.FillMode = D3D11_FILL_SOLID;
    rsd.CullMode = D3D11_CULL_NONE;
    rsd.DepthClipEnable = FALSE;
    device->CreateRasterizerState(&rsd, &m->rsNoCull);

    D3D11_BLEND_DESC bsd{};
    bsd.RenderTarget[0].BlendEnable = FALSE;
    bsd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    device->CreateBlendState(&bsd, &m->bsOpaque);

    D3D11_DEPTH_STENCIL_DESC dsd{};
    dsd.DepthEnable = FALSE;
    dsd.StencilEnable = FALSE;
    device->CreateDepthStencilState(&dsd, &m->dssOff);

    m_ready = true;
    m_have = 0;
    return true;
}

void RifeFrameGen::ResetHistory() {
    m_have = 0;
    m->cachedPairId = 0;
    m->cachedT = -1.0f;
}

bool RifeFrameGen::Ingest(
    ID3D11Texture2D* srcComposition,
    const float qRender[4],
    const vr::HmdRect2_t /*viewProj*/[2],
    std::string& outError
) {
    if (!m_ready || !srcComposition) {
        outError = "RifeFrameGen::Ingest invalid state";
        return false;
    }
    m->curIdx = 1 - m->curIdx;
    m->ctx->CopyResource(m->histTex[m->curIdx].Get(), srcComposition);
    normQuat(qRender, m->histQuat[m->curIdx]);
    m_have = std::min(2, m_have + 1);
    m->pairId++;
    m->cachedT = -1.0f;
    m->stats.ingests++;
    return true;
}

bool RifeFrameGen::Render(
    bool synthetic,
    float t,
    const float qOut[4],
    const vr::HmdRect2_t viewProj[2],
    ID3D11Texture2D* dstComposition,
    ID3D11RenderTargetView* dstRtv,
    std::string& outError
) {
    if (!m_ready || m_have < 1 || !dstComposition || !dstRtv) {
        outError = "RifeFrameGen::Render not ready";
        return false;
    }

    float qTarget[4];
    normQuat(qOut, qTarget);

    const int cur = m->curIdx;
    const int prev = 1 - cur;
    const bool doSynth = synthetic && (m_have >= 2);

    // Fast path for real frames when head orientation barely moved: zero resampling blur.
    if (!doSynth && quatAngleDeg(m->histQuat[cur], qTarget) < m->cfg.copyDeg) {
        m->ctx->CopyResource(dstComposition, m->histTex[cur].Get());
        m->stats.reals++;
        m->stats.copies++;
        return true;
    }

    float tanE[2][4];
    extractEyeTangents(viewProj, tanE);

    if (doSynth && (m->cachedPairId != m->pairId || std::fabs(m->cachedT - t) > 1e-4f)) {
        // 1. Run CSPrep to rotate prev into cur's camera & write shared D3D11/D3D12 inputs.
        PrepCbData pcb{};
        relRotRows(m->histQuat[prev], m->histQuat[cur], pcb.rA, pcb.rB, pcb.rC);
        std::memcpy(pcb.tanE, tanE, sizeof(tanE));
        pcb.dims[0] = static_cast<float>(m->rife.NetWidth());
        pcb.dims[1] = static_cast<float>(m->rife.NetHeight());
        pcb.dims[2] = static_cast<float>(m->rife.PadWidth());
        pcb.dims[3] = static_cast<float>(m->rife.PadHeight());
        m->ctx->UpdateSubresource(m->prepCb.Get(), 0, nullptr, &pcb, 0, 0);

        ID3D11RenderTargetView* nullRtv = nullptr;
        m->ctx->OMSetRenderTargets(1, &nullRtv, nullptr);

        ID3D11ShaderResourceView* srvs[2] = { m->histSrv[cur].Get(), m->histSrv[prev].Get() };
        ID3D11UnorderedAccessView* uavs[2] = { m->rife.Img0Uav(), m->rife.Img1Uav() };
        ID3D11SamplerState* smps[1] = { m->smpLinear.Get() };
        ID3D11Buffer* cbs[1] = { m->prepCb.Get() };

        m->ctx->CSSetShader(m->csPrep.Get(), nullptr, 0);
        m->ctx->CSSetConstantBuffers(0, 1, cbs);
        m->ctx->CSSetShaderResources(0, 2, srvs);
        m->ctx->CSSetSamplers(0, 1, smps);
        m->ctx->CSSetUnorderedAccessViews(0, 2, uavs, nullptr);
        m->ctx->Dispatch(
            static_cast<UINT>((m->rife.PadWidth() + 7) / 8),
            static_cast<UINT>((m->rife.PadHeight() + 7) / 8),
            2
        );

        ID3D11UnorderedAccessView* nullUavs[2] = { nullptr, nullptr };
        ID3D11ShaderResourceView* nullSrvs[2] = { nullptr, nullptr };
        m->ctx->CSSetUnorderedAccessViews(0, 2, nullUavs, nullptr);
        m->ctx->CSSetShaderResources(0, 2, nullSrvs);
        m->ctx->CSSetShader(nullptr, nullptr, 0);

        // 2. Execute DirectML RIFE 4.4 on GPU (fenced D3D11 -> D3D12 -> D3D11).
        if (!m->rife.Run(t, outError)) {
            m->stats.errors++;
            return false;
        }
        m->cachedPairId = m->pairId;
        m->cachedT = t;
    }

    // 3. Full-resolution output synthesis / rotation pass into dstRtv.
    SynthCbData scb{};
    relRotRows(m->histQuat[cur], qTarget, scb.oA, scb.oB, scb.oC);
    relRotRows(m->histQuat[prev], m->histQuat[cur], scb.pA, scb.pB, scb.pC);
    std::memcpy(scb.tanE, tanE, sizeof(tanE));
    scb.fullDims[0] = static_cast<float>(m->sbsW);
    scb.fullDims[1] = static_cast<float>(m->sbsH);
    scb.fullDims[2] = static_cast<float>(m->sbsW / 2);
    scb.fullDims[3] = static_cast<float>(m->sbsH);
    scb.neurDims[0] = static_cast<float>(m->rife.NetWidth());
    scb.neurDims[1] = static_cast<float>(m->rife.NetHeight());
    scb.neurDims[2] = static_cast<float>(m->rife.PadWidth());
    scb.neurDims[3] = static_cast<float>(m->rife.PadHeight());
    scb.params[0] = doSynth ? 1.0f : 0.0f;
    scb.params[1] = t;
    scb.params[2] = m->cfg.stillDiff;
    scb.params[3] = m->cfg.stillPx;
    m->ctx->UpdateSubresource(m->synthCb.Get(), 0, nullptr, &scb, 0, 0);

    D3D11_VIEWPORT vp{};
    vp.Width = static_cast<float>(m->sbsW);
    vp.Height = static_cast<float>(m->sbsH);
    vp.MaxDepth = 1.0f;
    D3D11_RECT scissor{ 0, 0, m->sbsW, m->sbsH };

    m->ctx->OMSetRenderTargets(1, &dstRtv, nullptr);
    m->ctx->OMSetBlendState(m->bsOpaque.Get(), nullptr, 0xFFFFFFFF);
    m->ctx->OMSetDepthStencilState(m->dssOff.Get(), 0);
    m->ctx->RSSetState(m->rsNoCull.Get());
    m->ctx->RSSetViewports(1, &vp);
    m->ctx->RSSetScissorRects(1, &scissor);
    m->ctx->IASetInputLayout(nullptr);
    m->ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    ID3D11Buffer* cbs[1] = { m->synthCb.Get() };
    ID3D11SamplerState* smps[1] = { m->smpLinear.Get() };
    ID3D11ShaderResourceView* srvs[4] = {
        m->histSrv[cur].Get(),
        m->histSrv[prev].Get(),
        m->rife.FlowSrv(),
        m->rife.MaskSrv(),
    };

    m->ctx->VSSetShader(m->vsFull.Get(), nullptr, 0);
    m->ctx->PSSetShader(m->psOut.Get(), nullptr, 0);
    m->ctx->PSSetConstantBuffers(0, 1, cbs);
    m->ctx->PSSetSamplers(0, 1, smps);
    m->ctx->PSSetShaderResources(0, 4, srvs);
    m->ctx->Draw(3, 0);

    ID3D11ShaderResourceView* nullSrvs[4] = { nullptr, nullptr, nullptr, nullptr };
    m->ctx->PSSetShaderResources(0, 4, nullSrvs);

    if (doSynth) {
        m->stats.synths++;
    } else {
        m->stats.reals++;
    }
    return true;
}

bool RifeFrameGen::WaitIdle() { return m->rife.WaitIdle(); }

RifeFrameGenStats RifeFrameGen::Stats() const {
    RifeFrameGenStats s = m->stats;
    s.rife = m->rife.Stats();
    return s;
}

} // namespace alvr_rife
