#include "RifeDirectML.h"
#include "RifeHipRdna4.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <d3d11_4.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <DirectML.h>
#include <wrl/client.h>

#pragma comment(lib, "d3dcompiler.lib")
#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace alvr_rife {
namespace {

using Microsoft::WRL::ComPtr;

constexpr int kMaxBlocks = 6;
constexpr int kConvBlock = 8;
constexpr float kLeakyAlpha = 0.2f;

struct AfxwV2Header {
    char magic[8];           // "AFXRIFE2"
    uint32_t version;        // 300
    uint32_t model;          // 426, 425, 4251, 4221
    uint32_t blocks;         // 4 or 5 (<= kMaxBlocks)
    uint32_t convblock;      // 8
    uint32_t headMidC;       // 16
    uint32_t headOutC;       // 4
    uint32_t alignPx;        // 64 for 4.26/4.25, 128 for 4.25-lite, 32 for 4.22-lite
    uint32_t flags;          // bit 0: ResConv residuals, bit 1: compact 5-ch final block
    uint32_t c[kMaxBlocks];
    uint32_t inPad[kMaxBlocks];
    uint32_t scale[kMaxBlocks];
    uint32_t lastOut[kMaxBlocks];
    uint64_t payload;
    uint8_t sourceSha256[32];
};
static_assert(sizeof(AfxwV2Header) == 176, "AFXRIFE2 header must be 176 bytes");

uint64_t alignUp(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

uint64_t dmlTensorBytes(uint32_t n, uint32_t c, uint32_t h, uint32_t w, uint32_t elemBytes) {
    uint64_t raw = static_cast<uint64_t>(n) * c * h * w * elemBytes;
    return alignUp(raw, 4);
}

std::string hrError(const char* step, HRESULT hr) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s failed (HRESULT 0x%08X)", step, static_cast<unsigned>(hr));
    return buf;
}

const char* modelDisplayName(uint32_t modelId) {
    switch (modelId) {
    case 426: return "RIFE 4.26";
    case 425: return "RIFE 4.25";
    case 4251: return "RIFE 4.25-lite";
    case 4221: return "RIFE 4.22-lite";
    default: return "RIFE v4.x";
    }
}

using PfnD3D12CreateDevice = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
using PfnD3D12SerializeRootSignature = HRESULT(WINAPI*)(
    const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**
);
using PfnDMLCreateDevice1 = HRESULT(WINAPI*)(
    ID3D12Device*, DML_CREATE_DEVICE_FLAGS, DML_FEATURE_LEVEL, REFIID, void**
);
using PfnDMLCreateDevice = HRESULT(WINAPI*)(
    ID3D12Device*, DML_CREATE_DEVICE_FLAGS, REFIID, void**
);

struct ParsedConvLayer {
    std::vector<uint16_t> weightFp16; // KRSC [K][3][3][C]
    std::vector<uint16_t> biasFp16;   // [K]
    int outC = 0;
    int inC = 0;
    int stride = 1;
    bool leaky = true;
};

struct ParsedModelWeights {
    AfxwV2Header hdr{};
    std::array<ParsedConvLayer, 4> head; // cnn0, cnn1, cnn2, cnn3_3x3
    std::vector<std::array<ParsedConvLayer, 11>> blocks; // conv0a, conv0b, convblock[0..7], lastconv
};

bool loadAfxwV2Weights(
    const wchar_t* path,
    ParsedModelWeights& outModel,
    std::string& outError
) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        outError = "Cannot open RIFE weights file";
        return false;
    }
    const auto fileSize = static_cast<size_t>(f.tellg());
    if (fileSize < sizeof(AfxwV2Header) + 4) {
        outError = "RIFE weights file is too small";
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(fileSize);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fileSize))) {
        outError = "Failed reading RIFE weights file";
        return false;
    }

    AfxwV2Header hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "AFXRIFE2", 8) != 0) {
        outError = "Invalid RIFE weights magic (expected AFXRIFE2)";
        return false;
    }
    if (hdr.version != 300 || hdr.blocks == 0 || hdr.blocks > 5 || hdr.convblock != kConvBlock
        || hdr.headMidC == 0 || hdr.headOutC != 4 || hdr.alignPx == 0) {
        outError = "Unsupported AFXRIFE2 weights version or architecture";
        return false;
    }
    if (sizeof(AfxwV2Header) + hdr.payload != fileSize || hdr.payload < 4) {
        outError = "AFXRIFE2 payload size mismatch";
        return false;
    }

    const uint8_t* payload = bytes.data() + sizeof(AfxwV2Header);
    const size_t payloadNoCrc = static_cast<size_t>(hdr.payload - 4);
    uint32_t crc = 2166136261u;
    for (size_t i = 0; i < payloadNoCrc; ++i) {
        crc = (crc ^ payload[i]) * 16777619u;
    }
    uint32_t expectedCrc = 0;
    std::memcpy(&expectedCrc, payload + payloadNoCrc, 4);
    if (crc != expectedCrc) {
        outError = "AFXRIFE2 checksum mismatch";
        return false;
    }

    size_t off = 0;
    auto readBytes = [&](void* dst, size_t n) -> bool {
        if (off + n > payloadNoCrc) return false;
        std::memcpy(dst, payload + off, n);
        off += n;
        return true;
    };

    auto readFp16Conv = [&](ParsedConvLayer& dst, int k, int c, int stride, bool leaky) -> bool {
        dst.outC = k;
        dst.inC = c;
        dst.stride = stride;
        dst.leaky = leaky;
        const size_t wCount = static_cast<size_t>(k) * 9 * c;
        dst.weightFp16.resize(wCount);
        dst.biasFp16.resize(static_cast<size_t>(k));
        return readBytes(dst.weightFp16.data(), wCount * 2)
            && readBytes(dst.biasFp16.data(), static_cast<size_t>(k) * 2);
    };

    outModel.hdr = hdr;
    const int hm = static_cast<int>(hdr.headMidC);
    const int hk = static_cast<int>(hdr.headOutC * 4);
    if (!readFp16Conv(outModel.head[0], hm, 4, 2, true)
        || !readFp16Conv(outModel.head[1], hm, hm, 1, true)
        || !readFp16Conv(outModel.head[2], hm, hm, 1, true)
        || !readFp16Conv(outModel.head[3], hk, hm, 1, false)) {
        outError = "Truncated Head encoder weights";
        return false;
    }

    outModel.blocks.resize(hdr.blocks);
    for (uint32_t b = 0; b < hdr.blocks; ++b) {
        const int c = static_cast<int>(hdr.c[b]);
        const int inPad = static_cast<int>(hdr.inPad[b]);
        const int lastOut = static_cast<int>(hdr.lastOut[b]);
        auto& blk = outModel.blocks[b];
        if (!readFp16Conv(blk[0], c / 2, inPad, 2, true)
            || !readFp16Conv(blk[1], c, c / 2, 2, true)) {
            outError = "Truncated IFBlock conv0 weights";
            return false;
        }
        const bool identityFolded = (hdr.flags & 0x4u) != 0u;
        for (int k = 0; k < kConvBlock; ++k) {
            // When identity (+x) is folded into W[o,o,1,1], ResConv is a single fused Conv2D+LeakyReLU.
            if (!readFp16Conv(blk[2 + k], c, c, 1, identityFolded)) {
                outError = "Truncated IFBlock convblock weights";
                return false;
            }
        }
        if (!readFp16Conv(blk[10], lastOut, c, 1, false)) {
            outError = "Truncated IFBlock lastconv weights";
            return false;
        }
    }

    if (off != payloadNoCrc) {
        outError = "Unexpected trailing bytes in AFXRIFE2 payload";
        return false;
    }
    return true;
}

// D3D12 HLSL shaders for Practical-RIFE v4.22-lite / v4.25 / v4.25-lite / v4.26.
// Supports both batch=1 (single eye via eyeBase) and batch=2 (both eyes via id.z).
const char* kRife426Hlsl = R"(
cbuffer RifeCb : register(b0) {
    uint W;
    uint H;
    uint w;
    uint h;
    uint blockIdx;
    uint scale;
    uint eyeBase;       // 0 when batch=2 or eye0; 1 when batch=1 eye1
    float tVal;
    uint blockCount;
    uint headIndex;     // 0 = img0/f0, 1 = img1/f1
    uint scale0;
    uint scale1;
    uint scale2;
    uint scale3;
    uint scale4;
    uint lastBlockCh;
};

Texture2D<float4> img0Tex : register(t0);
Texture2D<float4> img1Tex : register(t1);
Texture2D<float4> f0Tex : register(t2);
Texture2D<float4> f1Tex : register(t3);
ByteAddressBuffer headOutBuf : register(t4);
ByteAddressBuffer pyr0 : register(t5);
ByteAddressBuffer pyr1 : register(t6);
ByteAddressBuffer pyr2 : register(t7);
ByteAddressBuffer pyr3 : register(t8);
ByteAddressBuffer pyr4 : register(t9);

RWByteAddressBuffer packOut : register(u0);
RWTexture2D<float4> f0Out : register(u1);
RWTexture2D<float4> f1Out : register(u2);
RWTexture2D<float4> flowOut : register(u3);
RWTexture2D<float4> maskOut : register(u4);

float loadF16(ByteAddressBuffer buf, uint halfIdx) {
    uint word = buf.Load((halfIdx >> 1) * 4);
    uint h16 = (halfIdx & 1) ? (word >> 16) : (word & 0xFFFF);
    return f16tof32(h16);
}

uint pack2F16(float a, float b) {
    return (f32tof16(a) & 0xFFFF) | (f32tof16(b) << 16);
}

uint lastBase(uint eyeHalfOffset, uint w4, uint quadStride, uint numCh, uint yb, uint xb) {
    return eyeHalfOffset + ((yb >> 2) * w4 + (xb >> 2)) * quadStride + (((yb & 3) * 4 + (xb & 3)) * numCh);
}

void expandLevel(
    ByteAddressBuffer tb,
    uint sc,
    uint numCh,
    uint eye,
    uint X,
    uint Y,
    inout float4 flowAcc,
    inout float mkOut,
    inout float featOut[8],
    bool readMask,
    bool readFeat
) {
    uint wb = W / sc;
    uint hb = H / sc;
    uint w4 = wb >> 2;
    uint h4 = hb >> 2;
    uint quadStride = 16 * numCh;
    uint eyeHalfOffset = eye * (h4 * w4 * quadStride);

    if (sc == 1) {
        uint b00 = lastBase(eyeHalfOffset, w4, quadStride, numCh, Y, X);
        flowAcc.x += loadF16(tb, b00 + 0);
        flowAcc.y += loadF16(tb, b00 + 1);
        flowAcc.z += loadF16(tb, b00 + 2);
        flowAcc.w += loadF16(tb, b00 + 3);
        if (readMask) {
            mkOut = loadF16(tb, b00 + 4);
        }
        if (readFeat) {
            [unroll]
            for (uint c = 0; c < 8; ++c) {
                featOut[c] = loadF16(tb, b00 + 5 + c);
            }
        }
        return;
    }

    float inv = 1.0 / (float)sc;
    float sx = max(((float)X + 0.5) * inv - 0.5, 0.0);
    float sy = max(((float)Y + 0.5) * inv - 0.5, 0.0);
    uint x0 = min((uint)sx, wb - 1);
    uint y0 = min((uint)sy, hb - 1);
    uint x1 = min(x0 + 1, wb - 1);
    uint y1 = min(y0 + 1, hb - 1);
    float lx = sx - (float)x0;
    float ly = sy - (float)y0;
    uint b00 = lastBase(eyeHalfOffset, w4, quadStride, numCh, y0, x0);
    uint b01 = lastBase(eyeHalfOffset, w4, quadStride, numCh, y0, x1);
    uint b10 = lastBase(eyeHalfOffset, w4, quadStride, numCh, y1, x0);
    uint b11 = lastBase(eyeHalfOffset, w4, quadStride, numCh, y1, x1);
    float mul = (float)sc;

    float fl[4];
    [unroll]
    for (uint c = 0; c < 4; ++c) {
        float p00 = loadF16(tb, b00 + c);
        float p01 = loadF16(tb, b01 + c);
        float p10 = loadF16(tb, b10 + c);
        float p11 = loadF16(tb, b11 + c);
        fl[c] = lerp(lerp(p00, p01, lx), lerp(p10, p11, lx), ly) * mul;
    }
    flowAcc += float4(fl[0], fl[1], fl[2], fl[3]);

    if (readMask) {
        float p00 = loadF16(tb, b00 + 4);
        float p01 = loadF16(tb, b01 + 4);
        float p10 = loadF16(tb, b10 + 4);
        float p11 = loadF16(tb, b11 + 4);
        mkOut = lerp(lerp(p00, p01, lx), lerp(p10, p11, lx), ly);
    }
    if (readFeat) {
        [unroll]
        for (uint c = 0; c < 8; ++c) {
            float p00 = loadF16(tb, b00 + 5 + c);
            float p01 = loadF16(tb, b01 + 5 + c);
            float p10 = loadF16(tb, b10 + 5 + c);
            float p11 = loadF16(tb, b11 + 5 + c);
            featOut[c] = lerp(lerp(p00, p01, lx), lerp(p10, p11, lx), ly);
        }
    }
}

void predictPyramid(
    uint count,
    uint eye,
    uint X,
    uint Y,
    bool wantFeat,
    out float4 flowAcc,
    out float mkOut,
    out float featOut[8]
) {
    flowAcc = float4(0, 0, 0, 0);
    mkOut = 0.0;
    [unroll]
    for (uint i = 0; i < 8; ++i) featOut[i] = 0.0;

    if (count >= 1) {
        bool isLast = (count == 1);
        uint ch = (blockCount == 1) ? lastBlockCh : 13;
        expandLevel(pyr0, scale0, ch, eye, X, Y, flowAcc, mkOut, featOut, isLast, isLast && wantFeat);
    }
    if (count >= 2) {
        bool isLast = (count == 2);
        uint ch = (blockCount == 2) ? lastBlockCh : 13;
        expandLevel(pyr1, scale1, ch, eye, X, Y, flowAcc, mkOut, featOut, isLast, isLast && wantFeat);
    }
    if (count >= 3) {
        bool isLast = (count == 3);
        uint ch = (blockCount == 3) ? lastBlockCh : 13;
        expandLevel(pyr2, scale2, ch, eye, X, Y, flowAcc, mkOut, featOut, isLast, isLast && wantFeat);
    }
    if (count >= 4) {
        bool isLast = (count == 4);
        uint ch = (blockCount == 4) ? lastBlockCh : 13;
        expandLevel(pyr3, scale3, ch, eye, X, Y, flowAcc, mkOut, featOut, isLast, isLast && wantFeat);
    }
    if (count >= 5) {
        bool isLast = (count == 5);
        uint ch = (blockCount == 5) ? lastBlockCh : 13;
        expandLevel(pyr4, scale4, ch, eye, X, Y, flowAcc, mkOut, featOut, isLast, isLast && wantFeat);
    }
}

float3 sampleBorderRGB(Texture2D<float4> tex, uint xOffset, float x, float y) {
    float cx = clamp(x, 0.0, (float)(W - 1));
    float cy = clamp(y, 0.0, (float)(H - 1));
    uint x0 = (uint)cx;
    uint y0 = (uint)cy;
    uint x1 = min(x0 + 1, W - 1);
    uint y1 = min(y0 + 1, H - 1);
    float fx = cx - (float)x0;
    float fy = cy - (float)y0;
    float3 a = saturate(tex.Load(int3(xOffset + x0, y0, 0)).rgb);
    float3 b = saturate(tex.Load(int3(xOffset + x1, y0, 0)).rgb);
    float3 c = saturate(tex.Load(int3(xOffset + x0, y1, 0)).rgb);
    float3 d = saturate(tex.Load(int3(xOffset + x1, y1, 0)).rgb);
    return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
}

float4 sampleBorderFeat(Texture2D<float4> tex, uint xOffset, float x, float y) {
    float cx = clamp(x, 0.0, (float)(W - 1));
    float cy = clamp(y, 0.0, (float)(H - 1));
    uint x0 = (uint)cx;
    uint y0 = (uint)cy;
    uint x1 = min(x0 + 1, W - 1);
    uint y1 = min(y0 + 1, H - 1);
    float fx = cx - (float)x0;
    float fy = cy - (float)y0;
    float4 a = tex.Load(int3(xOffset + x0, y0, 0));
    float4 b = tex.Load(int3(xOffset + x1, y0, 0));
    float4 c = tex.Load(int3(xOffset + x0, y1, 0));
    float4 d = tex.Load(int3(xOffset + x1, y1, 0));
    return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
}

[numthreads(16, 8, 1)]
void CSHeadPack(uint3 id : SV_DispatchThreadID) {
    uint x = id.x;
    uint y = id.y;
    if (x >= W || y >= H) return;
    uint batchSlot = id.z;
    uint eye = eyeBase + batchSlot;
    uint eyeOffsetX = eye * W;
    float3 rgb = (headIndex == 0)
        ? saturate(img0Tex.Load(int3(eyeOffsetX + x, y, 0)).rgb)
        : saturate(img1Tex.Load(int3(eyeOffsetX + x, y, 0)).rgb);
    uint byteOff = ((batchSlot * H + y) * W + x) * 8;
    packOut.Store2(byteOff, uint2(pack2F16(rgb.r, rgb.g), pack2F16(rgb.b, 0.0)));
}

[numthreads(16, 8, 1)]
void CSHeadUnpack(uint3 id : SV_DispatchThreadID) {
    uint mx = id.x;
    uint my = id.y;
    uint halfW = W >> 1;
    uint halfH = H >> 1;
    if (mx >= halfW || my >= halfH) return;
    uint batchSlot = id.z;
    uint eye = eyeBase + batchSlot;
    uint eyeOffsetX = eye * W;

    uint baseByte = ((batchSlot * halfH + my) * halfW + mx) * 32; // 16 FP16 = 32 bytes
    [unroll]
    for (uint py = 0; py < 2; ++py) {
        [unroll]
        for (uint px = 0; px < 2; ++px) {
            uint subByte = baseByte + (py * 2 + px) * 8;
            uint2 pk = headOutBuf.Load2(subByte);
            float4 feat = float4(
                f16tof32(pk.x & 0xFFFF),
                f16tof32(pk.x >> 16),
                f16tof32(pk.y & 0xFFFF),
                f16tof32(pk.y >> 16)
            );
            uint2 dstPos = uint2(eyeOffsetX + mx * 2 + px, my * 2 + py);
            if (headIndex == 0) {
                f0Out[dstPos] = feat;
            } else {
                f1Out[dstPos] = feat;
            }
        }
    }
}

[numthreads(16, 8, 1)]
void CSBlockPack(uint3 id : SV_DispatchThreadID) {
    uint x = id.x;
    uint y = id.y;
    if (x >= w || y >= h) return;
    uint batchSlot = id.z;
    uint eye = eyeBase + batchSlot;
    uint eyeOffsetX = eye * W;

    uint taps = (scale == 1) ? 1 : 2;
    uint x0 = (scale == 1) ? x : (scale * x + scale / 2 - 1);
    uint y0 = (scale == 1) ? y : (scale * y + scale / 2 - 1);

    float3 sumA = 0;
    float3 sumB = 0;
    float4 sumFA = 0;
    float4 sumFB = 0;
    float sumMk = 0;
    float4 sumFl = 0;
    float sumFeat[8];
    [unroll]
    for (uint c = 0; c < 8; ++c) sumFeat[c] = 0.0;

    for (uint dy = 0; dy < taps; ++dy) {
        for (uint dx = 0; dx < taps; ++dx) {
            uint px = x0 + dx;
            uint py = y0 + dy;
            if (blockIdx == 0) {
                sumA += saturate(img0Tex.Load(int3(eyeOffsetX + px, py, 0)).rgb);
                sumB += saturate(img1Tex.Load(int3(eyeOffsetX + px, py, 0)).rgb);
                sumFA += f0Tex.Load(int3(eyeOffsetX + px, py, 0));
                sumFB += f1Tex.Load(int3(eyeOffsetX + px, py, 0));
            } else {
                float4 fl;
                float mk;
                float ft[8];
                predictPyramid(blockIdx, eye, px, py, true, fl, mk, ft);
                sumA += sampleBorderRGB(img0Tex, eyeOffsetX, (float)px + fl.x, (float)py + fl.y);
                sumB += sampleBorderRGB(img1Tex, eyeOffsetX, (float)px + fl.z, (float)py + fl.w);
                sumFA += sampleBorderFeat(f0Tex, eyeOffsetX, (float)px + fl.x, (float)py + fl.y);
                sumFB += sampleBorderFeat(f1Tex, eyeOffsetX, (float)px + fl.z, (float)py + fl.w);
                sumMk += mk;
                sumFl += fl;
                [unroll]
                for (uint k = 0; k < 8; ++k) sumFeat[k] += ft[k];
            }
        }
    }

    float invTaps = 1.0 / (float)(taps * taps);
    float3 cA = sumA * invTaps;
    float3 cB = sumB * invTaps;
    float4 fA = sumFA * invTaps;
    float4 fB = sumFB * invTaps;

    if (blockIdx == 0) {
        uint byteOff = ((batchSlot * h + y) * w + x) * 32;
        uint4 p0 = uint4(
            pack2F16(cA.r, cA.g),
            pack2F16(cA.b, cB.r),
            pack2F16(cB.g, cB.b),
            pack2F16(fA.x, fA.y)
        );
        uint4 p1 = uint4(
            pack2F16(fA.z, fA.w),
            pack2F16(fB.x, fB.y),
            pack2F16(fB.z, fB.w),
            pack2F16(tVal, 0.0)
        );
        packOut.Store4(byteOff, p0);
        packOut.Store4(byteOff + 16, p1);
    } else {
        float mk = sumMk * invTaps;
        float4 fl = sumFl * (invTaps / (float)scale);
        uint byteOff = ((batchSlot * h + y) * w + x) * 64;
        uint4 p0 = uint4(
            pack2F16(cA.r, cA.g),
            pack2F16(cA.b, cB.r),
            pack2F16(cB.g, cB.b),
            pack2F16(fA.x, fA.y)
        );
        uint4 p1 = uint4(
            pack2F16(fA.z, fA.w),
            pack2F16(fB.x, fB.y),
            pack2F16(fB.z, fB.w),
            pack2F16(tVal, mk)
        );
        uint4 p2 = uint4(
            pack2F16(sumFeat[0] * invTaps, sumFeat[1] * invTaps),
            pack2F16(sumFeat[2] * invTaps, sumFeat[3] * invTaps),
            pack2F16(sumFeat[4] * invTaps, sumFeat[5] * invTaps),
            pack2F16(sumFeat[6] * invTaps, sumFeat[7] * invTaps)
        );
        uint4 p3 = uint4(
            pack2F16(fl.x, fl.y),
            pack2F16(fl.z, fl.w),
            0,
            0
        );
        packOut.Store4(byteOff, p0);
        packOut.Store4(byteOff + 16, p1);
        packOut.Store4(byteOff + 32, p2);
        packOut.Store4(byteOff + 48, p3);
    }
}

[numthreads(16, 8, 1)]
void CSUpAcc(uint3 id : SV_DispatchThreadID) {
    uint X = id.x;
    uint Y = id.y;
    if (X >= W || Y >= H) return;
    uint eye = id.z;
    uint eyeOffsetX = eye * W;
    float4 fl;
    float mk;
    float dummyFeat[8];
    predictPyramid(blockCount, eye, X, Y, false, fl, mk, dummyFeat);
    flowOut[uint2(eyeOffsetX + X, Y)] = fl;
    maskOut[uint2(eyeOffsetX + X, Y)] = float4(mk, 0.0, 0.0, 0.0);
}
)";

struct RifeCbData {
    uint32_t W;
    uint32_t H;
    uint32_t w;
    uint32_t h;
    uint32_t blockIdx;
    uint32_t scale;
    uint32_t eyeBase;
    float tVal;
    uint32_t blockCount;
    uint32_t headIndex;
    uint32_t scale0;
    uint32_t scale1;
    uint32_t scale2;
    uint32_t scale3;
    uint32_t scale4;
    uint32_t lastBlockCh;
};
static_assert(sizeof(RifeCbData) == 64, "RifeCbData must be 16 DWORDs");

struct UniqueHandle {
    HANDLE value = nullptr;
    ~UniqueHandle() {
        if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value);
    }
};

} // namespace

struct RifeDirectML::Impl {
    RifeHipRdna4 hipRdna4;
    bool useHip = false;

    HMODULE d3d12Dll = nullptr;
    HMODULE dmlDll = nullptr;

    AfxwV2Header modelHdr{};

    ComPtr<ID3D11Device5> d11Dev5;
    ComPtr<ID3D11DeviceContext4> d11Ctx4;
    ComPtr<ID3D11Fence> d11Fence;

    ComPtr<ID3D12Device> d12Dev;
    ComPtr<ID3D12CommandQueue> d12Queue;
    ComPtr<ID3D12CommandAllocator> d12Alloc;
    ComPtr<ID3D12GraphicsCommandList> d12List;
    ComPtr<ID3D12Fence> d12Fence;
    UniqueHandle cpuFenceEvent;
    uint64_t fenceValue = 0;

    // GPU timestamp queries for telemetry (0=start, 1=end, 2..23=optional per-stage profile)
    ComPtr<ID3D12QueryHeap> queryHeap;
    ComPtr<ID3D12Resource> queryReadback;
    uint64_t gpuTimestampFreq = 0;
    double gpuMsSum = 0.0;
    uint64_t gpuMsSamples = 0;
    bool profileStages = false;

    // Shared D3D11 <-> D3D12 Texture2D resources (width = 2 * PadW, height = PadH)
    ComPtr<ID3D12Resource> d12Img0;
    ComPtr<ID3D12Resource> d12Img1;
    ComPtr<ID3D12Resource> d12Flow;
    ComPtr<ID3D12Resource> d12Mask;

    ComPtr<ID3D11Texture2D> d11Img0;
    ComPtr<ID3D11Texture2D> d11Img1;
    ComPtr<ID3D11Texture2D> d11Flow;
    ComPtr<ID3D11Texture2D> d11Mask;

    ComPtr<ID3D11UnorderedAccessView> d11Img0Uav;
    ComPtr<ID3D11UnorderedAccessView> d11Img1Uav;
    ComPtr<ID3D11ShaderResourceView> d11FlowSrv;
    ComPtr<ID3D11ShaderResourceView> d11MaskSrv;

    // Internal D3D12-only stereo Head feature textures (2 * PadW x PadH, RGBA16F)
    ComPtr<ID3D12Resource> f0Tex;
    ComPtr<ID3D12Resource> f1Tex;

    // D3D12 compute pipelines
    ComPtr<ID3D12RootSignature> rootSig;
    ComPtr<ID3D12PipelineState> psoHeadPack;
    ComPtr<ID3D12PipelineState> psoHeadUnpack;
    ComPtr<ID3D12PipelineState> psoBlockPack;
    ComPtr<ID3D12PipelineState> psoUpAcc;
    ComPtr<ID3D12DescriptorHeap> descHeap;
    UINT descSize = 0;

    // DirectML state
    ComPtr<IDMLDevice> dmlDev;
    ComPtr<IDMLDevice1> dmlDev1;
    ComPtr<IDMLCommandRecorder> dmlRecorder;

    ComPtr<ID3D12Resource> blockInBuf;           // Reused by Head and all IFBlocks
    ComPtr<ID3D12Resource> headOutBuf;           // [headBatch][H/2][W/2][16] FP16
    ComPtr<ID3D12Resource> pyrBuf[kMaxBlocks];   // Always holds both eyes: [2][H/(4*s)][W/(4*s)][lastOut] FP16
    ComPtr<ID3D12Resource> tempBuf;              // Shared DirectML temporary buffer

    struct GraphExec {
        ComPtr<IDMLCompiledOperator> compiled;
        ComPtr<ID3D12Resource> persistentBuf;
        ComPtr<IDMLBindingTable> execTable[2];   // [0] used for batch=2 or eye0; [1] used for batch=1 eye1
        UINT64 persistentSize = 0;
        UINT64 tempSize = 0;
        UINT descCount = 0;
        UINT batchSize = 1;
    };
    GraphExec headGraph;
    GraphExec blocks[kMaxBlocks];

    static constexpr UINT kShaderTableBase = 0;
    static constexpr UINT kDmlDescBase = 16;

    HRESULT createBuffer(
        D3D12_HEAP_TYPE heapType,
        uint64_t sizeBytes,
        D3D12_RESOURCE_FLAGS flags,
        D3D12_RESOURCE_STATES initialState,
        ComPtr<ID3D12Resource>& outBuf
    ) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = heapType;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = std::max<uint64_t>(256, alignUp(sizeBytes, 256));
        rd.Height = 1;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_UNKNOWN;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = flags;
        return d12Dev->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd, initialState, nullptr, IID_PPV_ARGS(&outBuf)
        );
    }

    HRESULT createLocalTex2D(
        UINT width,
        UINT height,
        DXGI_FORMAT format,
        D3D12_RESOURCE_STATES initialState,
        ComPtr<ID3D12Resource>& outTex
    ) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = width;
        rd.Height = height;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = format;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        return d12Dev->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd, initialState, nullptr, IID_PPV_ARGS(&outTex)
        );
    }

    HRESULT createSharedTex2D(
        UINT width,
        UINT height,
        DXGI_FORMAT format,
        D3D12_RESOURCE_FLAGS d12Flags,
        ComPtr<ID3D12Resource>& outD12,
        ComPtr<ID3D11Texture2D>& outD11,
        const char** failedStep = nullptr
    ) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = width;
        rd.Height = height;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = format;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        rd.Flags = d12Flags
            | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;

        HRESULT hr = d12Dev->CreateCommittedResource(
            &hp,
            D3D12_HEAP_FLAG_SHARED,
            &rd,
            D3D12_RESOURCE_STATE_COMMON,
            nullptr,
            IID_PPV_ARGS(&outD12)
        );
        if (FAILED(hr)) {
            if (failedStep) *failedStep = "CreateCommittedResource(SharedTex2D)";
            return hr;
        }

        UniqueHandle sharedHandle;
        hr = d12Dev->CreateSharedHandle(outD12.Get(), nullptr, GENERIC_ALL, nullptr, &sharedHandle.value);
        if (FAILED(hr)) {
            if (failedStep) *failedStep = "CreateSharedHandle(SharedTex2D)";
            return hr;
        }

        hr = d11Dev5->OpenSharedResource1(sharedHandle.value, IID_PPV_ARGS(&outD11));
        if (FAILED(hr) && failedStep) *failedStep = "OpenSharedResource1(SharedTex2D)";
        return hr;
    }

    void waitD12Cpu() {
        if (!d12Queue || !d12Fence) return;
        const uint64_t val = ++fenceValue;
        if (SUCCEEDED(d12Queue->Signal(d12Fence.Get(), val))) {
            if (d12Fence->GetCompletedValue() < val) {
                d12Fence->SetEventOnCompletion(val, cpuFenceEvent.value);
                WaitForSingleObject(cpuFenceEvent.value, 5000);
            }
        }
    }
};

RifeDirectML::RifeDirectML()
    : m(new Impl()) { }

RifeDirectML::~RifeDirectML() {
    Shutdown();
    delete m;
    m = nullptr;
}

ID3D11UnorderedAccessView* RifeDirectML::Img0Uav() const { return m->useHip ? m->hipRdna4.Img0Uav() : m->d11Img0Uav.Get(); }
ID3D11UnorderedAccessView* RifeDirectML::Img1Uav() const { return m->useHip ? m->hipRdna4.Img1Uav() : m->d11Img1Uav.Get(); }
ID3D11ShaderResourceView* RifeDirectML::FlowSrv() const { return m->useHip ? m->hipRdna4.FlowSrv() : m->d11FlowSrv.Get(); }
ID3D11ShaderResourceView* RifeDirectML::MaskSrv() const { return m->useHip ? m->hipRdna4.MaskSrv() : m->d11MaskSrv.Get(); }

void RifeDirectML::Shutdown() {
    if (!m) return;
    if (m->useHip) {
        m->hipRdna4.Shutdown();
        m->useHip = false;
    }
    if (m->d12Queue && m->d12Fence) {
        m->waitD12Cpu();
    }
    m->headGraph.execTable[0].Reset();
    m->headGraph.execTable[1].Reset();
    m->headGraph.persistentBuf.Reset();
    m->headGraph.compiled.Reset();
    for (auto& b : m->blocks) {
        b.execTable[0].Reset();
        b.execTable[1].Reset();
        b.persistentBuf.Reset();
        b.compiled.Reset();
    }
    m->tempBuf.Reset();
    for (auto& p : m->pyrBuf) p.Reset();
    m->headOutBuf.Reset();
    m->blockInBuf.Reset();
    m->f1Tex.Reset();
    m->f0Tex.Reset();
    m->dmlRecorder.Reset();
    m->dmlDev1.Reset();
    m->dmlDev.Reset();
    m->descHeap.Reset();
    m->psoUpAcc.Reset();
    m->psoBlockPack.Reset();
    m->psoHeadUnpack.Reset();
    m->psoHeadPack.Reset();
    m->rootSig.Reset();
    m->d11MaskSrv.Reset();
    m->d11FlowSrv.Reset();
    m->d11Img1Uav.Reset();
    m->d11Img0Uav.Reset();
    m->d11Mask.Reset();
    m->d11Flow.Reset();
    m->d11Img1.Reset();
    m->d11Img0.Reset();
    m->d12Mask.Reset();
    m->d12Flow.Reset();
    m->d12Img1.Reset();
    m->d12Img0.Reset();
    m->queryReadback.Reset();
    m->queryHeap.Reset();
    m->d12Fence.Reset();
    m->d12List.Reset();
    m->d12Alloc.Reset();
    m->d12Queue.Reset();
    m->d12Dev.Reset();
    m->d11Fence.Reset();
    m->d11Ctx4.Reset();
    m->d11Dev5.Reset();
    m_ready = false;
}

bool RifeDirectML::Init(
    ID3D11Device* d3d11Device,
    ID3D11DeviceContext* d3d11Context,
    int eyeWidth,
    int eyeHeight,
    float neuralScale,
    const wchar_t* weightsPath,
    std::string& outError
) {
    Shutdown();

    if (!d3d11Device || !d3d11Context || !weightsPath || !weightsPath[0]) {
        outError = "Invalid arguments to RifeDirectML::Init";
        return false;
    }

    // 0. Try native AMD RDNA 4 HIP FP8/FP16 WMMA backend first (gfx1200 / gfx1201),
    //    unless explicitly disabled via ALVR_RIFE_BACKEND=dml.
    char backendEnv[16]{};
    const bool forceDml = (GetEnvironmentVariableA("ALVR_RIFE_BACKEND", backendEnv, sizeof(backendEnv)) > 0
        && std::strcmp(backendEnv, "dml") == 0);
    if (!forceDml) {
        std::string hipErr;
        if (m->hipRdna4.Init(d3d11Device, d3d11Context, eyeWidth, eyeHeight, neuralScale, weightsPath, hipErr)) {
            m->useHip = true;
            m_netW = m->hipRdna4.NetWidth();
            m_netH = m->hipRdna4.NetHeight();
            m_padW = m->hipRdna4.PadWidth();
            m_padH = m->hipRdna4.PadHeight();
            m_stats = m->hipRdna4.Stats();
            m_ready = true;
            return true;
        }
        std::fprintf(stderr, "[RIFE] RDNA 4 HIP init skipped (%s), falling back to DirectML\n", hipErr.c_str());
    }

    // 1. Load AFXRIFE2 weights first so missing/invalid files fail fast and tell us alignPx.
    ParsedModelWeights parsed;
    if (!loadAfxwV2Weights(weightsPath, parsed, outError)) {
        return false;
    }
    m->modelHdr = parsed.hdr;
    const uint32_t numBlocks = parsed.hdr.blocks;
    const int align = static_cast<int>(parsed.hdr.alignPx);

    neuralScale = std::clamp(neuralScale, 0.2f, 1.0f);
    m_netW = std::max(align, static_cast<int>(std::lround(eyeWidth * neuralScale)));
    m_netH = std::max(align, static_cast<int>(std::lround(eyeHeight * neuralScale)));
    m_padW = ((m_netW + align - 1) / align) * align;
    m_padH = ((m_netH + align - 1) / align) * align;

    // Batch mode:
    //   0 = batch=1 everywhere
    //   1 = batch=2 for coarse blocks (sw < 832 && sh < 832), batch=1 for Head and fine block >= 832
    //   2 = batch=2 for Head + coarse blocks (< 832), batch=1 for fine block >= 832 (default)
    //   3 = batch=2 everywhere
    int batchMode = 2;
    char bmBuf[8]{};
    if (GetEnvironmentVariableA("ALVR_RIFE_BATCH_MODE", bmBuf, sizeof(bmBuf)) > 0) {
        batchMode = std::clamp(std::atoi(bmBuf), 0, 3);
    }

    m->headGraph.batchSize = (batchMode >= 2) ? 2u : 1u;
    for (uint32_t b = 0; b < numBlocks; ++b) {
        const uint32_t s = parsed.hdr.scale[b];
        const uint32_t sw = static_cast<uint32_t>(m_padW) / s;
        const uint32_t sh = static_cast<uint32_t>(m_padH) / s;
        if (batchMode == 0) {
            m->blocks[b].batchSize = 1u;
        } else if (batchMode == 3) {
            m->blocks[b].batchSize = 2u;
        } else {
            m->blocks[b].batchSize = (sw < 832 && sh < 832) ? 2u : 1u;
        }
    }

    // 2. Query D3D11.4 interfaces and DXGI adapter.
    HRESULT hr = d3d11Device->QueryInterface(IID_PPV_ARGS(&m->d11Dev5));
    if (FAILED(hr)) {
        outError = hrError("QueryInterface ID3D11Device5", hr);
        return false;
    }
    hr = d3d11Context->QueryInterface(IID_PPV_ARGS(&m->d11Ctx4));
    if (FAILED(hr)) {
        outError = hrError("QueryInterface ID3D11DeviceContext4", hr);
        return false;
    }

    ComPtr<IDXGIDevice> dxgiDev;
    ComPtr<IDXGIAdapter> adapter;
    if (FAILED(d3d11Device->QueryInterface(IID_PPV_ARGS(&dxgiDev)))
        || FAILED(dxgiDev->GetAdapter(&adapter))) {
        outError = "Failed to get DXGI adapter from D3D11 device";
        return false;
    }
    DXGI_ADAPTER_DESC adapterDesc{};
    adapter->GetDesc(&adapterDesc);

    // 3. Dynamically load d3d12.dll and DirectML.dll from System32.
    if (!m->d3d12Dll) {
        m->d3d12Dll = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    if (!m->dmlDll) {
        m->dmlDll = LoadLibraryExW(L"DirectML.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    if (!m->d3d12Dll || !m->dmlDll) {
        outError = !m->d3d12Dll ? "d3d12.dll not found" : "DirectML.dll not found (Windows 10 1903+ / Windows 11 required)";
        return false;
    }

    auto pD3D12CreateDevice = reinterpret_cast<PfnD3D12CreateDevice>(
        GetProcAddress(m->d3d12Dll, "D3D12CreateDevice")
    );
    auto pSerializeRootSig = reinterpret_cast<PfnD3D12SerializeRootSignature>(
        GetProcAddress(m->d3d12Dll, "D3D12SerializeRootSignature")
    );
    auto pDMLCreateDevice1 = reinterpret_cast<PfnDMLCreateDevice1>(
        GetProcAddress(m->dmlDll, "DMLCreateDevice1")
    );
    auto pDMLCreateDevice = reinterpret_cast<PfnDMLCreateDevice>(
        GetProcAddress(m->dmlDll, "DMLCreateDevice")
    );
    if (!pD3D12CreateDevice || !pSerializeRootSig || (!pDMLCreateDevice1 && !pDMLCreateDevice)) {
        outError = "Missing D3D12 or DirectML entry points";
        return false;
    }

    // 4. Create D3D12 device on the exact same adapter as D3D11.
    hr = pD3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&m->d12Dev));
    if (FAILED(hr)) {
        outError = hrError("D3D12CreateDevice", hr);
        return false;
    }

    D3D12_COMMAND_QUEUE_DESC qDesc{};
    qDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qDesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
    hr = m->d12Dev->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&m->d12Queue));
    if (FAILED(hr)) {
        qDesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        hr = m->d12Dev->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&m->d12Queue));
        if (FAILED(hr)) {
            outError = hrError("CreateCommandQueue", hr);
            return false;
        }
    }
    m->d12Queue->GetTimestampFrequency(&m->gpuTimestampFreq);

    hr = m->d12Dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m->d12Alloc));
    if (FAILED(hr)) {
        outError = hrError("CreateCommandAllocator", hr);
        return false;
    }
    hr = m->d12Dev->CreateCommandList(
        0, D3D12_COMMAND_LIST_TYPE_DIRECT, m->d12Alloc.Get(), nullptr, IID_PPV_ARGS(&m->d12List)
    );
    if (FAILED(hr)) {
        outError = hrError("CreateCommandList", hr);
        return false;
    }
    m->d12List->Close();

    // 5. Shared D3D11 <-> D3D12 Fence.
    hr = m->d12Dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&m->d12Fence));
    if (FAILED(hr)) {
        outError = hrError("CreateFence(SHARED)", hr);
        return false;
    }
    UniqueHandle hFence;
    hr = m->d12Dev->CreateSharedHandle(m->d12Fence.Get(), nullptr, GENERIC_ALL, nullptr, &hFence.value);
    if (FAILED(hr)) {
        outError = hrError("CreateSharedHandle(Fence)", hr);
        return false;
    }
    hr = m->d11Dev5->OpenSharedFence(hFence.value, IID_PPV_ARGS(&m->d11Fence));
    if (FAILED(hr)) {
        outError = hrError("OpenSharedFence", hr);
        return false;
    }
    m->cpuFenceEvent.value = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!m->cpuFenceEvent.value) {
        outError = "CreateEventW failed";
        return false;
    }

    D3D12_QUERY_HEAP_DESC qhDesc{};
    qhDesc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhDesc.Count = 24;
    if (SUCCEEDED(m->d12Dev->CreateQueryHeap(&qhDesc, IID_PPV_ARGS(&m->queryHeap)))) {
        m->createBuffer(
            D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, m->queryReadback
        );
    }
    char profBuf[8]{};
    m->profileStages = (GetEnvironmentVariableA("ALVR_RIFE_PROFILE", profBuf, sizeof(profBuf)) > 0 && profBuf[0] == '1');

    // 6. Create DirectML device.
    hr = E_FAIL;
    if (pDMLCreateDevice1) {
        const DML_FEATURE_LEVEL levels[] = {
#ifdef DML_FEATURE_LEVEL_6_0
            DML_FEATURE_LEVEL_6_0,
#endif
#ifdef DML_FEATURE_LEVEL_5_0
            DML_FEATURE_LEVEL_5_0,
#endif
#ifdef DML_FEATURE_LEVEL_4_0
            DML_FEATURE_LEVEL_4_0,
#endif
            DML_FEATURE_LEVEL_3_0,
            DML_FEATURE_LEVEL_2_1,
        };
        for (auto lvl : levels) {
            hr = pDMLCreateDevice1(m->d12Dev.Get(), DML_CREATE_DEVICE_FLAG_NONE, lvl, IID_PPV_ARGS(&m->dmlDev1));
            if (SUCCEEDED(hr) && m->dmlDev1) {
                m->dmlDev = m->dmlDev1;
                break;
            }
        }
    }
    if (FAILED(hr) && pDMLCreateDevice) {
        hr = pDMLCreateDevice(m->d12Dev.Get(), DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&m->dmlDev));
        if (SUCCEEDED(hr)) {
            m->dmlDev.As(&m->dmlDev1);
        }
    }
    if (FAILED(hr) || !m->dmlDev1) {
        outError = hrError("DMLCreateDevice1 (requires DirectML 1.1+)", hr);
        return false;
    }
    hr = m->dmlDev->CreateCommandRecorder(IID_PPV_ARGS(&m->dmlRecorder));
    if (FAILED(hr)) {
        outError = hrError("CreateCommandRecorder", hr);
        return false;
    }

    // 7. Create shared D3D11 <-> D3D12 Texture2Ds and stereo local Head feature textures.
    const UINT sbsW = static_cast<UINT>(m_padW * 2);
    const UINT sbsH = static_cast<UINT>(m_padH);
    const char* stepName = "CreateSharedTex2D";
    const char* texName = "img0";
    if (FAILED(hr = m->createSharedTex2D(
                   sbsW, sbsH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                   m->d12Img0, m->d11Img0, &stepName))
        || ((texName = "img1"), FAILED(hr = m->createSharedTex2D(
                   sbsW, sbsH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                   m->d12Img1, m->d11Img1, &stepName)))
        || ((texName = "flow"), FAILED(hr = m->createSharedTex2D(
                   sbsW, sbsH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                   m->d12Flow, m->d11Flow, &stepName)))
        || ((texName = "mask"), FAILED(hr = m->createSharedTex2D(
                   sbsW, sbsH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                   m->d12Mask, m->d11Mask, &stepName)))) {
        outError = std::string(texName) + " " + hrError(stepName, hr);
        return false;
    }

    if (FAILED(hr = d3d11Device->CreateUnorderedAccessView(m->d11Img0.Get(), nullptr, &m->d11Img0Uav))
        || FAILED(hr = d3d11Device->CreateUnorderedAccessView(m->d11Img1.Get(), nullptr, &m->d11Img1Uav))
        || FAILED(hr = d3d11Device->CreateShaderResourceView(m->d11Flow.Get(), nullptr, &m->d11FlowSrv))
        || FAILED(hr = d3d11Device->CreateShaderResourceView(m->d11Mask.Get(), nullptr, &m->d11MaskSrv))) {
        outError = hrError("Create D3D11 shared texture views", hr);
        return false;
    }

    if (FAILED(hr = m->createLocalTex2D(
                   sbsW, sbsH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, m->f0Tex))
        || FAILED(hr = m->createLocalTex2D(
                   sbsW, sbsH, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, m->f1Tex))) {
        outError = hrError("Create Head feature textures", hr);
        return false;
    }

    // 8. Create D3D12 working buffers.
    uint64_t maxBlockInBytes = dmlTensorBytes(
        m->headGraph.batchSize, 4, static_cast<uint32_t>(m_padH), static_cast<uint32_t>(m_padW), 2
    );
    for (uint32_t b = 0; b < numBlocks; ++b) {
        const uint32_t s = parsed.hdr.scale[b];
        const uint64_t bytes = dmlTensorBytes(
            m->blocks[b].batchSize, parsed.hdr.inPad[b],
            static_cast<uint32_t>(m_padH) / s, static_cast<uint32_t>(m_padW) / s, 2
        );
        maxBlockInBytes = std::max(maxBlockInBytes, bytes);
    }
    hr = m->createBuffer(
        D3D12_HEAP_TYPE_DEFAULT, maxBlockInBytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        m->blockInBuf
    );
    if (FAILED(hr)) {
        outError = hrError("Create blockInBuf", hr);
        return false;
    }

    const uint64_t headOutBytes = dmlTensorBytes(
        m->headGraph.batchSize, parsed.hdr.headOutC * 4,
        static_cast<uint32_t>(m_padH) / 2, static_cast<uint32_t>(m_padW) / 2, 2
    );
    hr = m->createBuffer(
        D3D12_HEAP_TYPE_DEFAULT, headOutBytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        m->headOutBuf
    );
    if (FAILED(hr)) {
        outError = hrError("Create headOutBuf", hr);
        return false;
    }

    for (uint32_t b = 0; b < numBlocks; ++b) {
        const uint32_t s = parsed.hdr.scale[b];
        const uint32_t h4 = static_cast<uint32_t>(m_padH) / (4 * s);
        const uint32_t w4 = static_cast<uint32_t>(m_padW) / (4 * s);
        // Always allocate space for 2 eyes so CSUpAcc reads both eyes uniformly.
        const uint64_t pyrBytes = dmlTensorBytes(2, parsed.hdr.lastOut[b], h4, w4, 2);
        hr = m->createBuffer(
            D3D12_HEAP_TYPE_DEFAULT, pyrBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            m->pyrBuf[b]
        );
        if (FAILED(hr)) {
            outError = hrError("Create pyrBuf", hr);
            return false;
        }
    }

    // 9. Compile D3D12 HLSL compute shaders.
    {
        D3D12_DESCRIPTOR_RANGE ranges[2]{};
        ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        ranges[0].NumDescriptors = 10; // t0..t9
        ranges[0].BaseShaderRegister = 0;
        ranges[0].OffsetInDescriptorsFromTableStart = 0;

        ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        ranges[1].NumDescriptors = 5; // u0..u4
        ranges[1].BaseShaderRegister = 0;
        ranges[1].OffsetInDescriptorsFromTableStart = 10;

        D3D12_ROOT_PARAMETER params[2]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.ShaderRegister = 0;
        params[0].Constants.RegisterSpace = 0;
        params[0].Constants.Num32BitValues = sizeof(RifeCbData) / 4;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable.NumDescriptorRanges = 2;
        params[1].DescriptorTable.pDescriptorRanges = ranges;
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC rsDesc{};
        rsDesc.NumParameters = 2;
        rsDesc.pParameters = params;

        ComPtr<ID3DBlob> sigBlob, errBlob;
        hr = pSerializeRootSig(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob);
        if (FAILED(hr)) {
            outError = errBlob ? std::string(static_cast<const char*>(errBlob->GetBufferPointer()))
                               : hrError("D3D12SerializeRootSignature", hr);
            return false;
        }
        hr = m->d12Dev->CreateRootSignature(
            0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&m->rootSig)
        );
        if (FAILED(hr)) {
            outError = hrError("CreateRootSignature", hr);
            return false;
        }

        auto compilePso = [&](const char* entry, ComPtr<ID3D12PipelineState>& outPso) -> bool {
            ComPtr<ID3DBlob> csBlob, csErr;
            HRESULT chr = D3DCompile(
                kRife426Hlsl, std::strlen(kRife426Hlsl), "rife426.hlsl", nullptr, nullptr,
                entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &csBlob, &csErr
            );
            if (FAILED(chr)) {
                outError = csErr ? std::string(static_cast<const char*>(csErr->GetBufferPointer()))
                                 : hrError(entry, chr);
                return false;
            }
            D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
            psoDesc.pRootSignature = m->rootSig.Get();
            psoDesc.CS = { csBlob->GetBufferPointer(), csBlob->GetBufferSize() };
            chr = m->d12Dev->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&outPso));
            if (FAILED(chr)) {
                outError = hrError("CreateComputePipelineState", chr);
                return false;
            }
            return true;
        };

        if (!compilePso("CSHeadPack", m->psoHeadPack)
            || !compilePso("CSHeadUnpack", m->psoHeadUnpack)
            || !compilePso("CSBlockPack", m->psoBlockPack)
            || !compilePso("CSUpAcc", m->psoUpAcc)) {
            return false;
        }
    }

    // 10. Build fused DirectML graphs.
    struct LayerUpload {
        ComPtr<ID3D12Resource> wBuf;
        ComPtr<ID3D12Resource> bBuf;
        uint64_t wBytes = 0;
        uint64_t bBytes = 0;
    };

    auto stageWeights = [&](const ParsedConvLayer& layer, LayerUpload& up) -> bool {
        up.wBytes = dmlTensorBytes(static_cast<uint32_t>(layer.outC), static_cast<uint32_t>(layer.inC), 3, 3, 2);
        up.bBytes = dmlTensorBytes(1, static_cast<uint32_t>(layer.outC), 1, 1, 2);
        HRESULT sh = m->createBuffer(
            D3D12_HEAP_TYPE_UPLOAD, up.wBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up.wBuf
        );
        if (SUCCEEDED(sh)) {
            sh = m->createBuffer(
                D3D12_HEAP_TYPE_UPLOAD, up.bBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, up.bBuf
            );
        }
        if (FAILED(sh)) {
            outError = hrError("Create weight upload buffers", sh);
            return false;
        }
        void* mapped = nullptr;
        if (SUCCEEDED(up.wBuf->Map(0, nullptr, &mapped))) {
            std::memset(mapped, 0, static_cast<size_t>(up.wBytes));
            std::memcpy(mapped, layer.weightFp16.data(), layer.weightFp16.size() * 2);
            up.wBuf->Unmap(0, nullptr);
        }
        if (SUCCEEDED(up.bBuf->Map(0, nullptr, &mapped))) {
            std::memset(mapped, 0, static_cast<size_t>(up.bBytes));
            std::memcpy(mapped, layer.biasFp16.data(), layer.biasFp16.size() * 2);
            up.bBuf->Unmap(0, nullptr);
        }
        return true;
    };

    DML_ACTIVATION_LEAKY_RELU_OPERATOR_DESC leakyDesc{};
    leakyDesc.Alpha = kLeakyAlpha;
    DML_OPERATOR_DESC fusedLeaky{};
    fusedLeaky.Type = DML_OPERATOR_ACTIVATION_LEAKY_RELU;
    fusedLeaky.Desc = &leakyDesc;

    auto createConvOp = [&](
        const ParsedConvLayer& layer,
        uint32_t batchN,
        uint32_t curH,
        uint32_t curW,
        ComPtr<IDMLOperator>& outOp
    ) -> bool {
        const uint32_t inC = static_cast<uint32_t>(layer.inC);
        const uint32_t outC = static_cast<uint32_t>(layer.outC);
        const uint32_t outH = curH / static_cast<uint32_t>(layer.stride);
        const uint32_t outW = curW / static_cast<uint32_t>(layer.stride);

        const UINT inSizes[4] = { batchN, inC, curH, curW };
        const UINT inStrides[4] = { curH * curW * inC, 1, curW * inC, inC };
        DML_BUFFER_TENSOR_DESC inBufDesc{};
        inBufDesc.DataType = DML_TENSOR_DATA_TYPE_FLOAT16;
        inBufDesc.Flags = DML_TENSOR_FLAG_NONE;
        inBufDesc.DimensionCount = 4;
        inBufDesc.Sizes = inSizes;
        inBufDesc.Strides = inStrides;
        inBufDesc.TotalTensorSizeInBytes = dmlTensorBytes(batchN, inC, curH, curW, 2);
        DML_TENSOR_DESC inDesc{ DML_TENSOR_TYPE_BUFFER, &inBufDesc };

        const UINT wSizes[4] = { outC, inC, 3, 3 };
        const UINT wStrides[4] = { 9 * inC, 1, 3 * inC, inC };
        DML_BUFFER_TENSOR_DESC wBufDesc{};
        wBufDesc.DataType = DML_TENSOR_DATA_TYPE_FLOAT16;
        wBufDesc.Flags = DML_TENSOR_FLAG_OWNED_BY_DML;
        wBufDesc.DimensionCount = 4;
        wBufDesc.Sizes = wSizes;
        wBufDesc.Strides = wStrides;
        wBufDesc.TotalTensorSizeInBytes = dmlTensorBytes(outC, inC, 3, 3, 2);
        DML_TENSOR_DESC wDesc{ DML_TENSOR_TYPE_BUFFER, &wBufDesc };

        const UINT bSizes[4] = { 1, outC, 1, 1 };
        const UINT bStrides[4] = { outC, 1, 1, 1 };
        DML_BUFFER_TENSOR_DESC bBufDesc{};
        bBufDesc.DataType = DML_TENSOR_DATA_TYPE_FLOAT16;
        bBufDesc.Flags = DML_TENSOR_FLAG_OWNED_BY_DML;
        bBufDesc.DimensionCount = 4;
        bBufDesc.Sizes = bSizes;
        bBufDesc.Strides = bStrides;
        bBufDesc.TotalTensorSizeInBytes = dmlTensorBytes(1, outC, 1, 1, 2);
        DML_TENSOR_DESC bDesc{ DML_TENSOR_TYPE_BUFFER, &bBufDesc };

        const UINT outSizes[4] = { batchN, outC, outH, outW };
        const UINT outStrides[4] = { outH * outW * outC, 1, outW * outC, outC };
        DML_BUFFER_TENSOR_DESC outBufDesc{};
        outBufDesc.DataType = DML_TENSOR_DATA_TYPE_FLOAT16;
        outBufDesc.Flags = DML_TENSOR_FLAG_NONE;
        outBufDesc.DimensionCount = 4;
        outBufDesc.Sizes = outSizes;
        outBufDesc.Strides = outStrides;
        outBufDesc.TotalTensorSizeInBytes = dmlTensorBytes(batchN, outC, outH, outW, 2);
        DML_TENSOR_DESC outDesc{ DML_TENSOR_TYPE_BUFFER, &outBufDesc };

        const UINT strides[2] = { static_cast<UINT>(layer.stride), static_cast<UINT>(layer.stride) };
        const UINT dilations[2] = { 1, 1 };
        const UINT pads[2] = { 1, 1 };
        const UINT outPads[2] = { 0, 0 };

        DML_CONVOLUTION_OPERATOR_DESC convDesc{};
        convDesc.InputTensor = &inDesc;
        convDesc.FilterTensor = &wDesc;
        convDesc.BiasTensor = &bDesc;
        convDesc.OutputTensor = &outDesc;
        convDesc.Mode = DML_CONVOLUTION_MODE_CROSS_CORRELATION;
        convDesc.Direction = DML_CONVOLUTION_DIRECTION_FORWARD;
        convDesc.DimensionCount = 2;
        convDesc.Strides = strides;
        convDesc.Dilations = dilations;
        convDesc.StartPadding = pads;
        convDesc.EndPadding = pads;
        convDesc.OutputPadding = outPads;
        convDesc.GroupCount = 1;
        convDesc.FusedActivation = layer.leaky ? &fusedLeaky : nullptr;

        DML_OPERATOR_DESC opDesc{ DML_OPERATOR_CONVOLUTION, &convDesc };
        HRESULT chr = m->dmlDev->CreateOperator(&opDesc, IID_PPV_ARGS(&outOp));
        if (FAILED(chr)) {
            outError = hrError("DirectML CreateOperator(Conv)", chr);
            return false;
        }
        return true;
    };

    auto createResAddOp = [&](
        uint32_t batchN,
        uint32_t c,
        uint32_t h,
        uint32_t w,
        ComPtr<IDMLOperator>& outOp
    ) -> bool {
        const UINT sizes[4] = { batchN, c, h, w };
        const UINT strides[4] = { h * w * c, 1, w * c, c };
        DML_BUFFER_TENSOR_DESC bufDesc{};
        bufDesc.DataType = DML_TENSOR_DATA_TYPE_FLOAT16;
        bufDesc.Flags = DML_TENSOR_FLAG_NONE;
        bufDesc.DimensionCount = 4;
        bufDesc.Sizes = sizes;
        bufDesc.Strides = strides;
        bufDesc.TotalTensorSizeInBytes = dmlTensorBytes(batchN, c, h, w, 2);
        DML_TENSOR_DESC tDesc{ DML_TENSOR_TYPE_BUFFER, &bufDesc };

        DML_ELEMENT_WISE_ADD1_OPERATOR_DESC addDesc{};
        addDesc.ATensor = &tDesc;
        addDesc.BTensor = &tDesc;
        addDesc.OutputTensor = &tDesc;
        addDesc.FusedActivation = &fusedLeaky;

        DML_OPERATOR_DESC opDesc{ DML_OPERATOR_ELEMENT_WISE_ADD1, &addDesc };
        HRESULT chr = m->dmlDev->CreateOperator(&opDesc, IID_PPV_ARGS(&outOp));
        if (FAILED(chr)) {
            outError = hrError("DirectML CreateOperator(Add1)", chr);
            return false;
        }
        return true;
    };

    UINT totalExecDescs = 0;
    UINT64 maxTempBytes = 0;
    std::vector<IDMLCompiledOperator*> initOpList;

    // 10a. Head encoder graph
    std::array<LayerUpload, 4> headUploads;
    {
        const uint32_t headN = m->headGraph.batchSize;
        uint32_t curH = static_cast<uint32_t>(m_padH);
        uint32_t curW = static_cast<uint32_t>(m_padW);
        std::array<ComPtr<IDMLOperator>, 4> ops;
        std::array<DML_OPERATOR_GRAPH_NODE_DESC, 4> opNodes{};
        std::array<DML_GRAPH_NODE_DESC, 4> nodes{};

        for (int li = 0; li < 4; ++li) {
            const auto& layer = parsed.head[li];
            if (!createConvOp(layer, headN, curH, curW, ops[li]) || !stageWeights(layer, headUploads[li])) {
                return false;
            }
            opNodes[li].Operator = ops[li].Get();
            nodes[li] = { DML_GRAPH_NODE_TYPE_OPERATOR, &opNodes[li] };
            curH /= static_cast<uint32_t>(layer.stride);
            curW /= static_cast<uint32_t>(layer.stride);
        }

        std::array<DML_INPUT_GRAPH_EDGE_DESC, 9> inEdgeDescs{};
        std::array<DML_GRAPH_EDGE_DESC, 9> inEdges{};
        inEdgeDescs[0] = { 0, 0, 0 };
        inEdges[0] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[0] };
        for (int li = 0; li < 4; ++li) {
            const int ew = 1 + 2 * li;
            inEdgeDescs[ew] = { static_cast<UINT>(ew), static_cast<UINT>(li), 1 };
            inEdges[ew] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[ew] };
            const int eb = 2 + 2 * li;
            inEdgeDescs[eb] = { static_cast<UINT>(eb), static_cast<UINT>(li), 2 };
            inEdges[eb] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[eb] };
        }

        std::array<DML_INTERMEDIATE_GRAPH_EDGE_DESC, 3> midEdgeDescs{};
        std::array<DML_GRAPH_EDGE_DESC, 3> midEdges{};
        for (int li = 0; li < 3; ++li) {
            midEdgeDescs[li] = { static_cast<UINT>(li), 0, static_cast<UINT>(li + 1), 0 };
            midEdges[li] = { DML_GRAPH_EDGE_TYPE_INTERMEDIATE, &midEdgeDescs[li] };
        }

        DML_OUTPUT_GRAPH_EDGE_DESC outEdgeDesc{ 3, 0, 0 };
        DML_GRAPH_EDGE_DESC outEdge{ DML_GRAPH_EDGE_TYPE_OUTPUT, &outEdgeDesc };

        DML_GRAPH_DESC graphDesc{};
        graphDesc.InputCount = 9;
        graphDesc.OutputCount = 1;
        graphDesc.NodeCount = 4;
        graphDesc.Nodes = nodes.data();
        graphDesc.InputEdgeCount = 9;
        graphDesc.InputEdges = inEdges.data();
        graphDesc.OutputEdgeCount = 1;
        graphDesc.OutputEdges = &outEdge;
        graphDesc.IntermediateEdgeCount = 3;
        graphDesc.IntermediateEdges = midEdges.data();

        hr = m->dmlDev1->CompileGraph(
            &graphDesc, DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION, IID_PPV_ARGS(&m->headGraph.compiled)
        );
        if (FAILED(hr)) {
            outError = hrError("DirectML CompileGraph(Head)", hr);
            return false;
        }
        const auto bp = m->headGraph.compiled->GetBindingProperties();
        m->headGraph.persistentSize = bp.PersistentResourceSize;
        m->headGraph.tempSize = bp.TemporaryResourceSize;
        m->headGraph.descCount = bp.RequiredDescriptorCount;
        totalExecDescs += bp.RequiredDescriptorCount;
        maxTempBytes = std::max(maxTempBytes, bp.TemporaryResourceSize);
        if (bp.PersistentResourceSize > 0) {
            hr = m->createBuffer(
                D3D12_HEAP_TYPE_DEFAULT, bp.PersistentResourceSize,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                m->headGraph.persistentBuf
            );
            if (FAILED(hr)) {
                outError = hrError("Create Head persistentBuf", hr);
                return false;
            }
        }
        initOpList.push_back(m->headGraph.compiled.Get());
    }

    // 10b. IFBlock graphs (11 fused Conv nodes when identity is folded, or 19 nodes with explicit Add1)
    const bool identityFolded = (parsed.hdr.flags & 0x4u) != 0u;
    std::vector<std::array<LayerUpload, 11>> blockUploads(numBlocks);
    for (uint32_t b = 0; b < numBlocks; ++b) {
        const uint32_t blkN = m->blocks[b].batchSize;
        const uint32_t s = parsed.hdr.scale[b];
        uint32_t curH = static_cast<uint32_t>(m_padH) / s;
        uint32_t curW = static_cast<uint32_t>(m_padW) / s;

        std::vector<ComPtr<IDMLOperator>> ops;
        std::vector<DML_OPERATOR_GRAPH_NODE_DESC> opNodes;
        std::vector<DML_GRAPH_NODE_DESC> nodes;
        std::array<DML_INPUT_GRAPH_EDGE_DESC, 23> inEdgeDescs{};
        std::array<DML_GRAPH_EDGE_DESC, 23> inEdges{};
        std::vector<DML_INTERMEDIATE_GRAPH_EDGE_DESC> midEdgeDescs;
        std::vector<DML_GRAPH_EDGE_DESC> midEdges;
        DML_OUTPUT_GRAPH_EDGE_DESC outEdgeDesc{};

        if (identityFolded) {
            ops.resize(11);
            opNodes.resize(11);
            nodes.resize(11);
            for (int li = 0; li < 11; ++li) {
                const auto& layer = parsed.blocks[b][li];
                if (!createConvOp(layer, blkN, curH, curW, ops[li]) || !stageWeights(layer, blockUploads[b][li])) {
                    return false;
                }
                opNodes[li].Operator = ops[li].Get();
                nodes[li] = { DML_GRAPH_NODE_TYPE_OPERATOR, &opNodes[li] };
                curH /= static_cast<uint32_t>(layer.stride);
                curW /= static_cast<uint32_t>(layer.stride);
            }
            inEdgeDescs[0] = { 0, 0, 0 };
            inEdges[0] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[0] };
            for (int li = 0; li < 11; ++li) {
                const int ew = 1 + 2 * li;
                inEdgeDescs[ew] = { static_cast<UINT>(ew), static_cast<UINT>(li), 1 };
                inEdges[ew] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[ew] };
                const int eb = 2 + 2 * li;
                inEdgeDescs[eb] = { static_cast<UINT>(eb), static_cast<UINT>(li), 2 };
                inEdges[eb] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[eb] };
            }
            midEdgeDescs.resize(10);
            midEdges.resize(10);
            for (int li = 0; li < 10; ++li) {
                midEdgeDescs[li] = { static_cast<UINT>(li), 0, static_cast<UINT>(li + 1), 0 };
                midEdges[li] = { DML_GRAPH_EDGE_TYPE_INTERMEDIATE, &midEdgeDescs[li] };
            }
            outEdgeDesc = { 10, 0, 0 };
        } else {
            ops.resize(19);
            opNodes.resize(19);
            nodes.resize(19);
            auto setNode = [&](int idx) {
                opNodes[idx].Operator = ops[idx].Get();
                nodes[idx] = { DML_GRAPH_NODE_TYPE_OPERATOR, &opNodes[idx] };
            };
            for (int li = 0; li < 2; ++li) {
                const auto& layer = parsed.blocks[b][li];
                if (!createConvOp(layer, blkN, curH, curW, ops[li]) || !stageWeights(layer, blockUploads[b][li])) {
                    return false;
                }
                setNode(li);
                curH /= static_cast<uint32_t>(layer.stride);
                curW /= static_cast<uint32_t>(layer.stride);
            }
            const uint32_t c = parsed.hdr.c[b];
            for (int k = 0; k < kConvBlock; ++k) {
                const auto& layer = parsed.blocks[b][2 + k];
                const int convNode = 2 + 2 * k;
                const int addNode = 3 + 2 * k;
                if (!createConvOp(layer, blkN, curH, curW, ops[convNode])
                    || !stageWeights(layer, blockUploads[b][2 + k])
                    || !createResAddOp(blkN, c, curH, curW, ops[addNode])) {
                    return false;
                }
                setNode(convNode);
                setNode(addNode);
            }
            {
                const auto& layer = parsed.blocks[b][10];
                if (!createConvOp(layer, blkN, curH, curW, ops[18]) || !stageWeights(layer, blockUploads[b][10])) {
                    return false;
                }
                setNode(18);
            }
            static constexpr UINT kConvNodeIdx[11] = { 0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18 };
            inEdgeDescs[0] = { 0, 0, 0 };
            inEdges[0] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[0] };
            for (int li = 0; li < 11; ++li) {
                const UINT nodeIdx = kConvNodeIdx[li];
                const int ew = 1 + 2 * li;
                inEdgeDescs[ew] = { static_cast<UINT>(ew), nodeIdx, 1 };
                inEdges[ew] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[ew] };
                const int eb = 2 + 2 * li;
                inEdgeDescs[eb] = { static_cast<UINT>(eb), nodeIdx, 2 };
                inEdges[eb] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[eb] };
            }
            midEdgeDescs.resize(26);
            midEdges.resize(26);
            int me = 0;
            auto addMid = [&](UINT fromNode, UINT toNode, UINT toInput) {
                midEdgeDescs[me] = { fromNode, 0, toNode, toInput };
                midEdges[me] = { DML_GRAPH_EDGE_TYPE_INTERMEDIATE, &midEdgeDescs[me] };
                ++me;
            };
            addMid(0, 1, 0);
            for (int k = 0; k < kConvBlock; ++k) {
                const UINT prevNode = (k == 0) ? 1u : static_cast<UINT>(3 + 2 * (k - 1));
                const UINT convNode = static_cast<UINT>(2 + 2 * k);
                const UINT addNode = static_cast<UINT>(3 + 2 * k);
                addMid(prevNode, convNode, 0);
                addMid(convNode, addNode, 0);
                addMid(prevNode, addNode, 1);
            }
            addMid(17, 18, 0);
            outEdgeDesc = { 18, 0, 0 };
        }

        DML_GRAPH_EDGE_DESC outEdge{ DML_GRAPH_EDGE_TYPE_OUTPUT, &outEdgeDesc };

        DML_GRAPH_DESC graphDesc{};
        graphDesc.InputCount = 23;
        graphDesc.OutputCount = 1;
        graphDesc.NodeCount = static_cast<UINT>(nodes.size());
        graphDesc.Nodes = nodes.data();
        graphDesc.InputEdgeCount = 23;
        graphDesc.InputEdges = inEdges.data();
        graphDesc.OutputEdgeCount = 1;
        graphDesc.OutputEdges = &outEdge;
        graphDesc.IntermediateEdgeCount = static_cast<UINT>(midEdges.size());
        graphDesc.IntermediateEdges = midEdges.data();

        hr = m->dmlDev1->CompileGraph(
            &graphDesc, DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION, IID_PPV_ARGS(&m->blocks[b].compiled)
        );
        if (FAILED(hr)) {
            outError = hrError("DirectML CompileGraph(IFBlock)", hr);
            return false;
        }
        const auto bp = m->blocks[b].compiled->GetBindingProperties();
        m->blocks[b].persistentSize = bp.PersistentResourceSize;
        m->blocks[b].tempSize = bp.TemporaryResourceSize;
        m->blocks[b].descCount = bp.RequiredDescriptorCount;
        // batch=1 blocks need 2 exec binding tables (eye 0 and eye 1 output offsets into pyrBuf[b]).
        const UINT numTables = (blkN == 1u) ? 2u : 1u;
        totalExecDescs += bp.RequiredDescriptorCount * numTables;
        maxTempBytes = std::max(maxTempBytes, bp.TemporaryResourceSize);

        if (bp.PersistentResourceSize > 0) {
            hr = m->createBuffer(
                D3D12_HEAP_TYPE_DEFAULT, bp.PersistentResourceSize,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                m->blocks[b].persistentBuf
            );
            if (FAILED(hr)) {
                outError = hrError("Create IFBlock persistentBuf", hr);
                return false;
            }
        }
        initOpList.push_back(m->blocks[b].compiled.Get());
    }

    // 11. Create DirectML operator initializer and unified descriptor heap.
    ComPtr<IDMLOperatorInitializer> initializer;
    hr = m->dmlDev->CreateOperatorInitializer(
        static_cast<UINT>(initOpList.size()), initOpList.data(), IID_PPV_ARGS(&initializer)
    );
    if (FAILED(hr)) {
        outError = hrError("CreateOperatorInitializer", hr);
        return false;
    }
    const auto initBp = initializer->GetBindingProperties();
    maxTempBytes = std::max(maxTempBytes, initBp.TemporaryResourceSize);

    if (maxTempBytes > 0) {
        hr = m->createBuffer(
            D3D12_HEAP_TYPE_DEFAULT, maxTempBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            m->tempBuf
        );
        if (FAILED(hr)) {
            outError = hrError("Create DirectML tempBuf", hr);
            return false;
        }
    }

    const UINT initDescBase = Impl::kDmlDescBase + totalExecDescs;
    const UINT totalHeapDescs = initDescBase + initBp.RequiredDescriptorCount;
    D3D12_DESCRIPTOR_HEAP_DESC heapDesc{};
    heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heapDesc.NumDescriptors = totalHeapDescs;
    heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    hr = m->d12Dev->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&m->descHeap));
    if (FAILED(hr)) {
        outError = hrError("CreateDescriptorHeap", hr);
        return false;
    }
    m->descSize = m->d12Dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    auto cpuHandleAt = [&](UINT idx) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = m->descHeap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(idx) * m->descSize;
        return h;
    };
    auto gpuHandleAt = [&](UINT idx) {
        D3D12_GPU_DESCRIPTOR_HANDLE h = m->descHeap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<UINT64>(idx) * m->descSize;
        return h;
    };

    // Populate shader descriptor table [0..14]
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC texSrv{};
        texSrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        texSrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        texSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        texSrv.Texture2D.MipLevels = 1;
        m->d12Dev->CreateShaderResourceView(m->d12Img0.Get(), &texSrv, cpuHandleAt(0));
        m->d12Dev->CreateShaderResourceView(m->d12Img1.Get(), &texSrv, cpuHandleAt(1));
        m->d12Dev->CreateShaderResourceView(m->f0Tex.Get(), &texSrv, cpuHandleAt(2));
        m->d12Dev->CreateShaderResourceView(m->f1Tex.Get(), &texSrv, cpuHandleAt(3));

        auto createRawSrv = [&](ID3D12Resource* res, UINT slot) {
            D3D12_SHADER_RESOURCE_VIEW_DESC rawSrv{};
            rawSrv.Format = DXGI_FORMAT_R32_TYPELESS;
            rawSrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            rawSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            rawSrv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            rawSrv.Buffer.NumElements = static_cast<UINT>(res->GetDesc().Width / 4);
            m->d12Dev->CreateShaderResourceView(res, &rawSrv, cpuHandleAt(slot));
        };
        createRawSrv(m->headOutBuf.Get(), 4);
        for (uint32_t b = 0; b < 5; ++b) {
            ID3D12Resource* res = (b < numBlocks) ? m->pyrBuf[b].Get() : m->pyrBuf[0].Get();
            createRawSrv(res, 5 + b);
        }

        D3D12_UNORDERED_ACCESS_VIEW_DESC rawUav{};
        rawUav.Format = DXGI_FORMAT_R32_TYPELESS;
        rawUav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        rawUav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        rawUav.Buffer.NumElements = static_cast<UINT>(m->blockInBuf->GetDesc().Width / 4);
        m->d12Dev->CreateUnorderedAccessView(m->blockInBuf.Get(), nullptr, &rawUav, cpuHandleAt(10));

        D3D12_UNORDERED_ACCESS_VIEW_DESC texUav{};
        texUav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        texUav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        m->d12Dev->CreateUnorderedAccessView(m->f0Tex.Get(), nullptr, &texUav, cpuHandleAt(11));
        m->d12Dev->CreateUnorderedAccessView(m->f1Tex.Get(), nullptr, &texUav, cpuHandleAt(12));
        m->d12Dev->CreateUnorderedAccessView(m->d12Flow.Get(), nullptr, &texUav, cpuHandleAt(13));
        m->d12Dev->CreateUnorderedAccessView(m->d12Mask.Get(), nullptr, &texUav, cpuHandleAt(14));
    }

    // 12. Execute DirectML initialization.
    {
        DML_BINDING_TABLE_DESC initBtDesc{};
        initBtDesc.Dispatchable = initializer.Get();
        initBtDesc.CPUDescriptorHandle = cpuHandleAt(initDescBase);
        initBtDesc.GPUDescriptorHandle = gpuHandleAt(initDescBase);
        initBtDesc.SizeInDescriptors = initBp.RequiredDescriptorCount;

        ComPtr<IDMLBindingTable> initTable;
        hr = m->dmlDev->CreateBindingTable(&initBtDesc, IID_PPV_ARGS(&initTable));
        if (FAILED(hr)) {
            outError = hrError("CreateBindingTable(Init)", hr);
            return false;
        }
        if (initBp.TemporaryResourceSize > 0) {
            DML_BUFFER_BINDING tempBind{ m->tempBuf.Get(), 0, initBp.TemporaryResourceSize };
            DML_BINDING_DESC tempDesc{ DML_BINDING_TYPE_BUFFER, &tempBind };
            initTable->BindTemporaryResource(&tempDesc);
        }

        const size_t totalOps = initOpList.size();
        std::vector<DML_BINDING_DESC> initInputDescs(totalOps);
        std::vector<DML_BINDING_DESC> initOutputDescs(totalOps);
        std::vector<DML_BUFFER_BINDING> persistBinds(totalOps);
        std::vector<DML_BUFFER_ARRAY_BINDING> arrBinds(totalOps);

        std::array<DML_BUFFER_BINDING, 9> headInBinds{};
        headInBinds[0] = { nullptr, 0, 0 };
        for (int li = 0; li < 4; ++li) {
            headInBinds[1 + 2 * li] = { headUploads[li].wBuf.Get(), 0, headUploads[li].wBytes };
            headInBinds[2 + 2 * li] = { headUploads[li].bBuf.Get(), 0, headUploads[li].bBytes };
        }
        arrBinds[0] = { 9, headInBinds.data() };
        initInputDescs[0] = { DML_BINDING_TYPE_BUFFER_ARRAY, &arrBinds[0] };
        if (m->headGraph.persistentSize > 0) {
            persistBinds[0] = { m->headGraph.persistentBuf.Get(), 0, m->headGraph.persistentSize };
            initOutputDescs[0] = { DML_BINDING_TYPE_BUFFER, &persistBinds[0] };
        } else {
            initOutputDescs[0] = { DML_BINDING_TYPE_NONE, nullptr };
        }

        std::vector<std::array<DML_BUFFER_BINDING, 23>> blkInBinds(numBlocks);
        for (uint32_t b = 0; b < numBlocks; ++b) {
            const size_t opIdx = 1 + b;
            blkInBinds[b][0] = { nullptr, 0, 0 };
            for (int li = 0; li < 11; ++li) {
                blkInBinds[b][1 + 2 * li] = { blockUploads[b][li].wBuf.Get(), 0, blockUploads[b][li].wBytes };
                blkInBinds[b][2 + 2 * li] = { blockUploads[b][li].bBuf.Get(), 0, blockUploads[b][li].bBytes };
            }
            arrBinds[opIdx] = { 23, blkInBinds[b].data() };
            initInputDescs[opIdx] = { DML_BINDING_TYPE_BUFFER_ARRAY, &arrBinds[opIdx] };
            if (m->blocks[b].persistentSize > 0) {
                persistBinds[opIdx] = { m->blocks[b].persistentBuf.Get(), 0, m->blocks[b].persistentSize };
                initOutputDescs[opIdx] = { DML_BINDING_TYPE_BUFFER, &persistBinds[opIdx] };
            } else {
                initOutputDescs[opIdx] = { DML_BINDING_TYPE_NONE, nullptr };
            }
        }

        initTable->BindInputs(static_cast<UINT>(totalOps), initInputDescs.data());
        initTable->BindOutputs(static_cast<UINT>(totalOps), initOutputDescs.data());

        hr = m->d12Alloc->Reset();
        if (SUCCEEDED(hr)) hr = m->d12List->Reset(m->d12Alloc.Get(), nullptr);
        if (FAILED(hr)) {
            outError = hrError("Reset D3D12 init command list", hr);
            return false;
        }
        ID3D12DescriptorHeap* heaps[] = { m->descHeap.Get() };
        m->d12List->SetDescriptorHeaps(1, heaps);
        m->dmlRecorder->RecordDispatch(m->d12List.Get(), initializer.Get(), initTable.Get());
        hr = m->d12List->Close();
        if (FAILED(hr)) {
            outError = hrError("Close D3D12 init command list", hr);
            return false;
        }
        ID3D12CommandList* lists[] = { m->d12List.Get() };
        m->d12Queue->ExecuteCommandLists(1, lists);
        m->waitD12Cpu();
    }

    // 13. Pre-create persistent execution binding tables.
    UINT curDesc = Impl::kDmlDescBase;
    auto setupExecTable = [&](
        Impl::GraphExec& g,
        int tableSlot,
        UINT inputCount,
        ID3D12Resource* inRes,
        uint64_t inBytes,
        ID3D12Resource* outRes,
        uint64_t outOffset,
        uint64_t outBytes
    ) -> bool {
        DML_BINDING_TABLE_DESC btDesc{};
        btDesc.Dispatchable = g.compiled.Get();
        btDesc.CPUDescriptorHandle = cpuHandleAt(curDesc);
        btDesc.GPUDescriptorHandle = gpuHandleAt(curDesc);
        btDesc.SizeInDescriptors = g.descCount;
        curDesc += g.descCount;

        HRESULT bhr = m->dmlDev->CreateBindingTable(&btDesc, IID_PPV_ARGS(&g.execTable[tableSlot]));
        if (FAILED(bhr)) {
            outError = hrError("CreateBindingTable(Exec)", bhr);
            return false;
        }
        if (g.persistentSize > 0) {
            DML_BUFFER_BINDING pb{ g.persistentBuf.Get(), 0, g.persistentSize };
            DML_BINDING_DESC pd{ DML_BINDING_TYPE_BUFFER, &pb };
            g.execTable[tableSlot]->BindPersistentResource(&pd);
        }
        if (g.tempSize > 0) {
            DML_BUFFER_BINDING tb{ m->tempBuf.Get(), 0, g.tempSize };
            DML_BINDING_DESC td{ DML_BINDING_TYPE_BUFFER, &tb };
            g.execTable[tableSlot]->BindTemporaryResource(&td);
        }

        std::vector<DML_BINDING_DESC> execIn(inputCount, { DML_BINDING_TYPE_NONE, nullptr });
        DML_BUFFER_BINDING inBind{ inRes, 0, inBytes };
        execIn[0] = { DML_BINDING_TYPE_BUFFER, &inBind };
        DML_BUFFER_BINDING outBind{ outRes, outOffset, outBytes };
        DML_BINDING_DESC execOut{ DML_BINDING_TYPE_BUFFER, &outBind };

        g.execTable[tableSlot]->BindInputs(inputCount, execIn.data());
        g.execTable[tableSlot]->BindOutputs(1, &execOut);
        return true;
    };

    const uint64_t headInBytes = dmlTensorBytes(
        m->headGraph.batchSize, 4, static_cast<uint32_t>(m_padH), static_cast<uint32_t>(m_padW), 2
    );
    if (!setupExecTable(m->headGraph, 0, 9, m->blockInBuf.Get(), headInBytes, m->headOutBuf.Get(), 0, headOutBytes)) {
        return false;
    }

    for (uint32_t b = 0; b < numBlocks; ++b) {
        const uint32_t blkN = m->blocks[b].batchSize;
        const uint32_t s = parsed.hdr.scale[b];
        const uint32_t sh = static_cast<uint32_t>(m_padH) / s;
        const uint32_t sw = static_cast<uint32_t>(m_padW) / s;
        const uint64_t inBytes = dmlTensorBytes(blkN, parsed.hdr.inPad[b], sh, sw, 2);
        const uint64_t singleOutBytes = dmlTensorBytes(1, parsed.hdr.lastOut[b], sh / 4, sw / 4, 2);
        if (blkN == 2u) {
            if (!setupExecTable(
                    m->blocks[b], 0, 23, m->blockInBuf.Get(), inBytes, m->pyrBuf[b].Get(), 0, singleOutBytes * 2)) {
                return false;
            }
        } else {
            if (!setupExecTable(
                    m->blocks[b], 0, 23, m->blockInBuf.Get(), inBytes, m->pyrBuf[b].Get(), 0, singleOutBytes)
                || !setupExecTable(
                    m->blocks[b], 1, 23, m->blockInBuf.Get(), inBytes, m->pyrBuf[b].Get(), singleOutBytes, singleOutBytes)) {
                return false;
            }
        }
    }

    char adapterName[128] = "";
    WideCharToMultiByte(CP_UTF8, 0, adapterDesc.Description, -1, adapterName, sizeof(adapterName), nullptr, nullptr);
    std::snprintf(
        m_stats.info,
        sizeof(m_stats.info),
        "%s DirectML FP16 (%dx%d net / %dx%d pad, bm=%d) on %s",
        modelDisplayName(parsed.hdr.model),
        m_netW,
        m_netH,
        m_padW,
        m_padH,
        batchMode,
        adapterName
    );
    m_ready = true;
    return true;
}

bool RifeDirectML::Run(float t, std::string& outError) {
    if (!m_ready) {
        outError = "RifeDirectML not initialized";
        return false;
    }
    if (m->useHip) {
        const bool ok = m->hipRdna4.Run(t, outError);
        m_stats = m->hipRdna4.Stats();
        return ok;
    }

    const uint64_t d11DoneVal = ++m->fenceValue;
    HRESULT hr = m->d11Ctx4->Signal(m->d11Fence.Get(), d11DoneVal);
    if (FAILED(hr)) {
        m_stats.failures++;
        outError = hrError("D3D11 Signal shared fence", hr);
        return false;
    }
    m->d11Ctx4->Flush();

    if (m->d12Fence->GetCompletedValue() < m->fenceValue - 1) {
        m->d12Fence->SetEventOnCompletion(m->fenceValue - 1, m->cpuFenceEvent.value);
        WaitForSingleObject(m->cpuFenceEvent.value, 500);
    }

    if (m->queryReadback && m->gpuTimestampFreq > 0 && m_stats.runs > 0) {
        uint64_t* ts = nullptr;
        D3D12_RANGE readRange{ 0, 24 * sizeof(uint64_t) };
        if (SUCCEEDED(m->queryReadback->Map(0, &readRange, reinterpret_cast<void**>(&ts)))) {
            if (ts[1] > ts[0]) {
                const double toMs = 1000.0 / static_cast<double>(m->gpuTimestampFreq);
                const float ms = static_cast<float>(static_cast<double>(ts[1] - ts[0]) * toMs);
                m_stats.lastGpuMs = ms;
                m->gpuMsSum += ms;
                m->gpuMsSamples++;
                m_stats.avgGpuMs = static_cast<float>(m->gpuMsSum / static_cast<double>(m->gpuMsSamples));
                if (m->profileStages && m_stats.runs == 15) {
                    const uint32_t nb = m->modelHdr.blocks;
                    std::printf(
                        "[PROFILE 2eyes] total=%.2f ms | Head=%.3f ms",
                        ms,
                        static_cast<double>(ts[2] - ts[0]) * toMs
                    );
                    uint64_t prev = ts[2];
                    for (uint32_t b = 0; b < nb; ++b) {
                        uint64_t tBlk = ts[3 + b];
                        std::printf(" | b%u(N%u)=%.3f", b, m->blocks[b].batchSize, static_cast<double>(tBlk - prev) * toMs);
                        prev = tBlk;
                    }
                    uint64_t tUp = ts[3 + nb];
                    std::printf(" | UpAcc=%.3f ms\n", static_cast<double>(tUp - prev) * toMs);
                }
            }
            D3D12_RANGE writeRange{ 0, 0 };
            m->queryReadback->Unmap(0, &writeRange);
        }
    }

    hr = m->d12Alloc->Reset();
    if (SUCCEEDED(hr)) hr = m->d12List->Reset(m->d12Alloc.Get(), nullptr);
    if (FAILED(hr)) {
        m_stats.failures++;
        outError = hrError("Reset D3D12 run command list", hr);
        return false;
    }

    auto* cmd = m->d12List.Get();
    ID3D12DescriptorHeap* heaps[] = { m->descHeap.Get() };
    cmd->SetDescriptorHeaps(1, heaps);

    auto uavBarrier = [&]() {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b.UAV.pResource = nullptr;
        cmd->ResourceBarrier(1, &b);
    };

    auto transition = [&](ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = res;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = before;
        b.Transition.StateAfter = after;
        cmd->ResourceBarrier(1, &b);
    };

    {
        D3D12_RESOURCE_BARRIER trans[4]{};
        auto setT = [&](int idx, ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
            trans[idx].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            trans[idx].Transition.pResource = res;
            trans[idx].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            trans[idx].Transition.StateBefore = before;
            trans[idx].Transition.StateAfter = after;
        };
        setT(0, m->d12Img0.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        setT(1, m->d12Img1.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        setT(2, m->d12Flow.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        setT(3, m->d12Mask.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd->ResourceBarrier(4, trans);
    }

    if (m->queryHeap) {
        cmd->EndQuery(m->queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    }

    const uint32_t numBlocks = m->modelHdr.blocks;
    const uint32_t lastCh = m->modelHdr.lastOut[numBlocks - 1] / 16;
    const D3D12_GPU_DESCRIPTOR_HANDLE shaderTableGpu = m->descHeap->GetGPUDescriptorHandleForHeapStart();

    RifeCbData baseCb{};
    baseCb.W = static_cast<uint32_t>(m_padW);
    baseCb.H = static_cast<uint32_t>(m_padH);
    baseCb.tVal = t;
    baseCb.blockCount = numBlocks;
    baseCb.scale0 = m->modelHdr.scale[0];
    baseCb.scale1 = m->modelHdr.scale[1];
    baseCb.scale2 = m->modelHdr.scale[2];
    baseCb.scale3 = m->modelHdr.scale[3];
    baseCb.scale4 = m->modelHdr.scale[4];
    baseCb.lastBlockCh = lastCh;

    // A. Head feature encoder for both eyes (img0 -> f0Tex, img1 -> f1Tex)
    {
        const uint32_t headN = m->headGraph.batchSize;
        const uint32_t passes = (headN == 2u) ? 1u : 2u;
        for (uint32_t hi = 0; hi < 2; ++hi) {
            for (uint32_t p = 0; p < passes; ++p) {
                RifeCbData cb = baseCb;
                cb.w = cb.W;
                cb.h = cb.H;
                cb.headIndex = hi;
                cb.eyeBase = p;

                cmd->SetComputeRootSignature(m->rootSig.Get());
                cmd->SetPipelineState(m->psoHeadPack.Get());
                cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
                cmd->SetComputeRootDescriptorTable(1, shaderTableGpu);
                cmd->Dispatch((cb.W + 15) / 16, (cb.H + 7) / 8, headN);
                uavBarrier();

                m->dmlRecorder->RecordDispatch(cmd, m->headGraph.compiled.Get(), m->headGraph.execTable[0].Get());
                cmd->SetDescriptorHeaps(1, heaps);

                transition(m->headOutBuf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

                cmd->SetComputeRootSignature(m->rootSig.Get());
                cmd->SetPipelineState(m->psoHeadUnpack.Get());
                cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
                cmd->SetComputeRootDescriptorTable(1, shaderTableGpu);
                cmd->Dispatch(((cb.W >> 1) + 15) / 16, ((cb.H >> 1) + 7) / 8, headN);

                transition(m->headOutBuf.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
        }

        D3D12_RESOURCE_BARRIER toSrv[2]{};
        toSrv[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        toSrv[0].Transition = { m->f0Tex.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        toSrv[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        toSrv[1].Transition = { m->f1Tex.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
        cmd->ResourceBarrier(2, toSrv);
        if (m->profileStages && m->queryHeap) {
            cmd->EndQuery(m->queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);
        }
    }

    // B. Coarse-to-fine IFBlock pyramid (both eyes per block)
    for (uint32_t b = 0; b < numBlocks; ++b) {
        const uint32_t blkN = m->blocks[b].batchSize;
        const uint32_t passes = (blkN == 2u) ? 1u : 2u;
        const uint32_t s = m->modelHdr.scale[b];
        const uint32_t sw = static_cast<uint32_t>(m_padW) / s;
        const uint32_t sh = static_cast<uint32_t>(m_padH) / s;

        if (b > 0) {
            transition(m->pyrBuf[b - 1].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }

        for (uint32_t p = 0; p < passes; ++p) {
            RifeCbData cb = baseCb;
            cb.w = sw;
            cb.h = sh;
            cb.blockIdx = b;
            cb.scale = s;
            cb.eyeBase = p;

            cmd->SetComputeRootSignature(m->rootSig.Get());
            cmd->SetPipelineState(m->psoBlockPack.Get());
            cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
            cmd->SetComputeRootDescriptorTable(1, shaderTableGpu);
            cmd->Dispatch((sw + 15) / 16, (sh + 7) / 8, blkN);
            uavBarrier();

            m->dmlRecorder->RecordDispatch(cmd, m->blocks[b].compiled.Get(), m->blocks[b].execTable[p].Get());
            cmd->SetDescriptorHeaps(1, heaps);
            uavBarrier();
        }
        if (m->profileStages && m->queryHeap) {
            cmd->EndQuery(m->queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 3 + b);
        }
    }

    // C. Accumulate flow & extract final mask for both eyes in one dispatch
    transition(m->pyrBuf[numBlocks - 1].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    {
        RifeCbData upCb = baseCb;
        upCb.w = upCb.W;
        upCb.h = upCb.H;
        upCb.blockIdx = numBlocks;
        upCb.scale = 1;
        upCb.eyeBase = 0;

        cmd->SetComputeRootSignature(m->rootSig.Get());
        cmd->SetPipelineState(m->psoUpAcc.Get());
        cmd->SetComputeRoot32BitConstants(0, sizeof(upCb) / 4, &upCb, 0);
        cmd->SetComputeRootDescriptorTable(1, shaderTableGpu);
        cmd->Dispatch((upCb.W + 15) / 16, (upCb.H + 7) / 8, 2);
        if (m->profileStages && m->queryHeap) {
            cmd->EndQuery(m->queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 3 + numBlocks);
        }
    }

    // Reset pyrBufs and f0/f1Tex back to UNORDERED_ACCESS for next frame
    {
        std::vector<D3D12_RESOURCE_BARRIER> toUav(numBlocks + 2);
        for (uint32_t b = 0; b < numBlocks; ++b) {
            toUav[b].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            toUav[b].Transition = { m->pyrBuf[b].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        }
        toUav[numBlocks].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        toUav[numBlocks].Transition = { m->f0Tex.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        toUav[numBlocks + 1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        toUav[numBlocks + 1].Transition = { m->f1Tex.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
        cmd->ResourceBarrier(static_cast<UINT>(toUav.size()), toUav.data());
    }

    if (m->queryHeap && m->queryReadback) {
        cmd->EndQuery(m->queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        const UINT resolveCount = m->profileStages ? (4 + numBlocks) : 2;
        cmd->ResolveQueryData(m->queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, resolveCount, m->queryReadback.Get(), 0);
    }

    {
        D3D12_RESOURCE_BARRIER trans[4]{};
        auto setT = [&](int idx, ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
            trans[idx].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            trans[idx].Transition.pResource = res;
            trans[idx].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            trans[idx].Transition.StateBefore = before;
            trans[idx].Transition.StateAfter = after;
        };
        setT(0, m->d12Img0.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
        setT(1, m->d12Img1.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
        setT(2, m->d12Flow.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        setT(3, m->d12Mask.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        cmd->ResourceBarrier(4, trans);
    }

    hr = cmd->Close();
    if (FAILED(hr)) {
        m_stats.failures++;
        outError = hrError("Close D3D12 run command list", hr);
        return false;
    }

    m->d12Queue->Wait(m->d12Fence.Get(), d11DoneVal);
    ID3D12CommandList* lists[] = { cmd };
    m->d12Queue->ExecuteCommandLists(1, lists);
    const uint64_t d12DoneVal = ++m->fenceValue;
    m->d12Queue->Signal(m->d12Fence.Get(), d12DoneVal);

    hr = m->d11Ctx4->Wait(m->d11Fence.Get(), d12DoneVal);
    if (FAILED(hr)) {
        m_stats.failures++;
        outError = hrError("D3D11 Wait shared fence", hr);
        return false;
    }

    m_stats.runs++;
    return true;
}

bool RifeDirectML::WaitIdle() {
    if (!m_ready) return false;
    if (m->useHip) {
        const bool ok = m->hipRdna4.WaitIdle();
        m_stats = m->hipRdna4.Stats();
        return ok;
    }
    m->waitD12Cpu();
    return true;
}

} // namespace alvr_rife
