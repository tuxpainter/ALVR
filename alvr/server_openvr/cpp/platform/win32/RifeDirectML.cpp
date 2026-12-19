#include "RifeDirectML.h"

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

constexpr int kBlocks = 4;
constexpr int kConvBlock = 8;
constexpr int kC[kBlocks] = { 192, 128, 96, 64 };
constexpr int kIn[kBlocks] = { 7, 12, 12, 12 };
constexpr int kInPad[kBlocks] = { 8, 16, 16, 16 };
constexpr int kScale[kBlocks] = { 8, 4, 2, 1 };
constexpr int kLast = 24;
constexpr float kLeakyAlpha = 0.2f;

struct AfxwHeader {
    char magic[8];
    uint32_t version;
    uint32_t model;
    uint32_t blocks;
    uint32_t convblock;
    uint32_t c[4];
    uint32_t in[4];
    uint32_t inPad[4];
    uint32_t scale[4];
    uint64_t payload;
    uint8_t sourceSha256[32];
};
static_assert(sizeof(AfxwHeader) == 128, "AFXRIFE1 header must be 128 bytes");

uint16_t floatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t halfMant = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) halfMant += 1u;
        return static_cast<uint16_t>(sign | halfMant);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & 0x00001000u) != 0u) {
        half += 1u;
    }
    return static_cast<uint16_t>(half);
}

float decodeE4M3(uint8_t byteVal, float scale) {
    uint8_t mag = byteVal & 0x7Fu;
    float v = 0.0f;
    if (mag < 8u) {
        v = static_cast<float>(mag) / 512.0f;
    } else if (mag < 127u) {
        int exp = static_cast<int>(mag >> 3) - 10;
        v = static_cast<float>(8u + (mag & 7u)) * std::ldexp(1.0f, exp);
    }
    v *= scale;
    return (byteVal & 0x80u) ? -v : v;
}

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

// Dynamic loaders so we do not require DirectML.lib or hard-link d3d12.dll.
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

struct ParsedBlockWeights {
    std::array<ParsedConvLayer, 11> layers; // conv0a, conv0b, convblock[0..7], lastconv
};

bool loadAfxwWeights(
    const wchar_t* path,
    std::array<ParsedBlockWeights, kBlocks>& outBlocks,
    std::string& outError
) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        outError = "Cannot open RIFE weights file";
        return false;
    }
    const auto fileSize = static_cast<size_t>(f.tellg());
    if (fileSize < sizeof(AfxwHeader) + 4) {
        outError = "RIFE weights file is too small";
        return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(fileSize);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fileSize))) {
        outError = "Failed reading RIFE weights file";
        return false;
    }

    AfxwHeader hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "AFXRIFE1", 8) != 0) {
        outError = "Invalid RIFE weights magic (expected AFXRIFE1)";
        return false;
    }
    if (hdr.version != 208 || hdr.model != 44 || hdr.blocks != kBlocks || hdr.convblock != kConvBlock) {
        outError = "Unsupported AFXRIFE1 weights version/architecture (expected layout 208, RIFE 4.4)";
        return false;
    }
    if (sizeof(AfxwHeader) + hdr.payload != fileSize || hdr.payload < 4) {
        outError = "AFXRIFE1 payload size mismatch";
        return false;
    }

    const uint8_t* payload = bytes.data() + sizeof(AfxwHeader);
    const size_t payloadNoCrc = static_cast<size_t>(hdr.payload - 4);
    uint32_t crc = 2166136261u;
    for (size_t i = 0; i < payloadNoCrc; ++i) {
        crc = (crc ^ payload[i]) * 16777619u;
    }
    uint32_t expectedCrc = 0;
    std::memcpy(&expectedCrc, payload + payloadNoCrc, 4);
    if (crc != expectedCrc) {
        outError = "AFXRIFE1 checksum mismatch";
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

    auto readFp8Conv = [&](ParsedConvLayer& dst, int c) -> bool {
        dst.outC = c;
        dst.inC = c;
        dst.stride = 1;
        dst.leaky = true;
        const size_t count = static_cast<size_t>(9) * c * c;
        std::vector<uint8_t> packed(count);
        std::vector<float> scales(static_cast<size_t>(c));
        dst.biasFp16.resize(static_cast<size_t>(c));
        if (!readBytes(packed.data(), count)
            || !readBytes(scales.data(), static_cast<size_t>(c) * 4)
            || !readBytes(dst.biasFp16.data(), static_cast<size_t>(c) * 2)) {
            return false;
        }
        dst.weightFp16.assign(count, 0);
        // Exact inverse of AirFrameXR export_weights.py fp8_features() lane swizzle.
        size_t pos = 0;
        for (int y = 0; y < 3; ++y) {
            for (int group = 0; group < c; group += 32) {
                for (int x = 0; x < 3; ++x) {
                    for (int blk = 0; blk < c; blk += 16) {
                        for (int lane = 0; lane < 32; ++lane) {
                            for (int sub = 0; sub < 2; ++sub) {
                                int oc = blk + (lane >> 3) * 4 + ((lane >> 2) & 1) + 2 * sub;
                                size_t base = (static_cast<size_t>(oc) * 9 + y * 3 + x) * c
                                    + group + (lane & 3) * 4;
                                float sc = scales[static_cast<size_t>(oc)];
                                for (int j = 0; j < 4; ++j) {
                                    dst.weightFp16[base + j] = floatToHalf(decodeE4M3(packed[pos++], sc));
                                }
                                for (int j = 0; j < 4; ++j) {
                                    dst.weightFp16[base + 16 + j] = floatToHalf(decodeE4M3(packed[pos++], sc));
                                }
                            }
                        }
                    }
                }
            }
        }
        return pos == count;
    };

    for (int b = 0; b < kBlocks; ++b) {
        const int c = kC[b];
        auto& blk = outBlocks[b];
        if (!readFp16Conv(blk.layers[0], c / 2, kInPad[b], 2, true)) {
            outError = "Truncated conv0a weights";
            return false;
        }
        if (!readFp16Conv(blk.layers[1], c, c / 2, 2, true)) {
            outError = "Truncated conv0b weights";
            return false;
        }
        for (int k = 0; k < kConvBlock; ++k) {
            bool ok = (b >= 2) ? readFp8Conv(blk.layers[2 + k], c)
                               : readFp16Conv(blk.layers[2 + k], c, c, 1, true);
            if (!ok) {
                outError = "Truncated convblock weights";
                return false;
            }
        }
        // lastconv: FP16 [24][3][3][c] + FP32 bias [24]
        auto& last = blk.layers[10];
        last.outC = kLast;
        last.inC = c;
        last.stride = 1;
        last.leaky = false;
        const size_t wCount = static_cast<size_t>(kLast) * 9 * c;
        last.weightFp16.resize(wCount);
        std::array<float, kLast> biasF32{};
        if (!readBytes(last.weightFp16.data(), wCount * 2)
            || !readBytes(biasF32.data(), kLast * 4)) {
            outError = "Truncated lastconv weights";
            return false;
        }
        last.biasFp16.resize(kLast);
        for (int i = 0; i < kLast; ++i) {
            last.biasFp16[static_cast<size_t>(i)] = floatToHalf(biasF32[static_cast<size_t>(i)]);
        }
    }

    if (off != payloadNoCrc) {
        outError = "Unexpected trailing bytes in AFXRIFE1 payload";
        return false;
    }
    return true;
}

// D3D12 HLSL CSBlockPack & CSUpAcc shaders (SM 5.0, exact RIFE 4.4 pyramid math matching AirFrameXR).
const char* kRifePyramidHlsl = R"(
cbuffer RifeCb : register(b0) {
    uint W;
    uint H;
    uint w;
    uint h;
    uint blockIdx;
    uint scale;
    uint eyeOffsetX;
    float tVal;
};

Texture2D<float4> img0Tex : register(t0);
Texture2D<float4> img1Tex : register(t1);
ByteAddressBuffer pyr0 : register(t2);
ByteAddressBuffer pyr1 : register(t3);
ByteAddressBuffer pyr2 : register(t4);
ByteAddressBuffer pyr3 : register(t5);

RWByteAddressBuffer packOut : register(u0);
RWTexture2D<float4> flowOut : register(u1);
RWTexture2D<float4> maskOut : register(u2);

float loadF16(ByteAddressBuffer buf, uint halfIdx) {
    uint word = buf.Load((halfIdx >> 1) * 4);
    uint h16 = (halfIdx & 1) ? (word >> 16) : (word & 0xFFFF);
    return f16tof32(h16);
}

uint pack2F16(float a, float b) {
    return (f32tof16(a) & 0xFFFF) | (f32tof16(b) << 16);
}

uint lastBase(uint w4, uint y, uint x) {
    return ((y >> 1) * w4 + (x >> 1)) * 24 + ((y & 1) * 2 + (x & 1)) * 5;
}

void expandLevel(ByteAddressBuffer tb, uint sc, uint X, uint Y, inout float f0, inout float f1, inout float f2, inout float f3, inout float mk, bool assignInit) {
    float inv = 1.0 / (2.0 * (float)sc);
    uint w2 = W / (2 * sc);
    uint h2 = H / (2 * sc);
    uint w4 = w2 >> 1;
    float sx = max(((float)X + 0.5) * inv - 0.5, 0.0);
    float sy = max(((float)Y + 0.5) * inv - 0.5, 0.0);
    uint x0 = min((uint)sx, w2 - 1);
    uint y0 = min((uint)sy, h2 - 1);
    uint x1 = min(x0 + 1, w2 - 1);
    uint y1 = min(y0 + 1, h2 - 1);
    float lx = sx - (float)x0;
    float ly = sy - (float)y0;
    uint b00 = lastBase(w4, y0, x0);
    uint b01 = lastBase(w4, y0, x1);
    uint b10 = lastBase(w4, y1, x0);
    uint b11 = lastBase(w4, y1, x1);
    float mul = 2.0 * (float)sc;

    float v[5];
    [unroll]
    for (uint c = 0; c < 5; ++c) {
        float p00 = loadF16(tb, b00 + c);
        float p01 = loadF16(tb, b01 + c);
        float p10 = loadF16(tb, b10 + c);
        float p11 = loadF16(tb, b11 + c);
        float val = lerp(lerp(p00, p01, lx), lerp(p10, p11, lx), ly);
        v[c] = (c < 4) ? (val * mul) : val;
    }

    if (assignInit) {
        f0 = v[0]; f1 = v[1]; f2 = v[2]; f3 = v[3]; mk = v[4];
    } else {
        f0 += v[0]; f1 += v[1]; f2 += v[2]; f3 += v[3]; mk += v[4];
    }
}

void predictPyramid(uint count, uint X, uint Y, out float f0, out float f1, out float f2, out float f3, out float mk) {
    f0 = 0; f1 = 0; f2 = 0; f3 = 0; mk = 0;
    expandLevel(pyr0, 8, X, Y, f0, f1, f2, f3, mk, true);
    if (count >= 2) expandLevel(pyr1, 4, X, Y, f0, f1, f2, f3, mk, false);
    if (count >= 3) expandLevel(pyr2, 2, X, Y, f0, f1, f2, f3, mk, false);
    if (count >= 4) expandLevel(pyr3, 1, X, Y, f0, f1, f2, f3, mk, false);
}

float3 sampleBorder(Texture2D<float4> tex, float x, float y) {
    float cx = clamp(x, 0.0, (float)(W - 1));
    float cy = clamp(y, 0.0, (float)(H - 1));
    uint x0 = (uint)cx;
    uint y0 = (uint)cy;
    uint x1 = min(x0 + 1, W - 1);
    uint y1 = min(y0 + 1, H - 1);
    float fx = cx - (float)x0;
    float fy = cy - (float)y0;
    float3 a = saturate(tex.Load(int3(eyeOffsetX + x0, y0, 0)).rgb);
    float3 b = saturate(tex.Load(int3(eyeOffsetX + x1, y0, 0)).rgb);
    float3 c = saturate(tex.Load(int3(eyeOffsetX + x0, y1, 0)).rgb);
    float3 d = saturate(tex.Load(int3(eyeOffsetX + x1, y1, 0)).rgb);
    return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
}

[numthreads(16, 8, 1)]
void CSBlockPack(uint3 id : SV_DispatchThreadID) {
    uint x = id.x;
    uint y = id.y;
    if (x >= w || y >= h) return;

    uint taps = (scale == 1) ? 1 : 2;
    uint x0 = (scale == 1) ? x : (scale * x + scale / 2 - 1);
    uint y0 = (scale == 1) ? y : (scale * y + scale / 2 - 1);

    float3 sumA = 0;
    float3 sumB = 0;
    float sumMk = 0;
    float4 sumFl = 0;

    for (uint dy = 0; dy < taps; ++dy) {
        for (uint dx = 0; dx < taps; ++dx) {
            uint px = x0 + dx;
            uint py = y0 + dy;
            if (blockIdx == 0) {
                sumA += saturate(img0Tex.Load(int3(eyeOffsetX + px, py, 0)).rgb);
                sumB += saturate(img1Tex.Load(int3(eyeOffsetX + px, py, 0)).rgb);
            } else {
                float f0, f1, f2, f3, mk;
                predictPyramid(blockIdx, px, py, f0, f1, f2, f3, mk);
                sumA += sampleBorder(img0Tex, (float)px + f0, (float)py + f1);
                sumB += sampleBorder(img1Tex, (float)px + f2, (float)py + f3);
                sumMk += mk;
                sumFl += float4(f0, f1, f2, f3);
            }
        }
    }

    float invTaps = 1.0 / (float)(taps * taps);
    float3 cA = sumA * invTaps;
    float3 cB = sumB * invTaps;

    if (blockIdx == 0) {
        // 8 halves = 16 bytes
        uint byteOff = (y * w + x) * 16;
        uint4 packed = uint4(
            pack2F16(cA.r, cA.g),
            pack2F16(cA.b, cB.r),
            pack2F16(cB.g, cB.b),
            pack2F16(tVal, 0.0)
        );
        packOut.Store4(byteOff, packed);
    } else {
        // 16 halves = 32 bytes
        float invS = invTaps / (float)scale;
        float mk = sumMk * invTaps;
        float4 fl = sumFl * invS;
        uint byteOff = (y * w + x) * 32;
        uint4 p0 = uint4(
            pack2F16(cA.r, cA.g),
            pack2F16(cA.b, cB.r),
            pack2F16(cB.g, cB.b),
            pack2F16(tVal, mk)
        );
        uint4 p1 = uint4(
            pack2F16(fl.x, fl.y),
            pack2F16(fl.z, fl.w),
            0,
            0
        );
        packOut.Store4(byteOff, p0);
        packOut.Store4(byteOff + 16, p1);
    }
}

[numthreads(16, 8, 1)]
void CSUpAcc(uint3 id : SV_DispatchThreadID) {
    uint X = id.x;
    uint Y = id.y;
    if (X >= W || Y >= H) return;
    float f0, f1, f2, f3, mk;
    predictPyramid(4, X, Y, f0, f1, f2, f3, mk);
    flowOut[uint2(eyeOffsetX + X, Y)] = float4(f0, f1, f2, f3);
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
    uint32_t eyeOffsetX;
    float tVal;
};

struct UniqueHandle {
    HANDLE value = nullptr;
    ~UniqueHandle() {
        if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value);
    }
};

} // namespace

struct RifeDirectML::Impl {
    HMODULE d3d12Dll = nullptr;
    HMODULE dmlDll = nullptr;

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

    // GPU timestamp queries for telemetry
    ComPtr<ID3D12QueryHeap> queryHeap;
    ComPtr<ID3D12Resource> queryReadback;
    uint64_t gpuTimestampFreq = 0;
    double gpuMsSum = 0.0;
    uint64_t gpuMsSamples = 0;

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

    // D3D12 compute pipelines for pack & up_acc
    ComPtr<ID3D12RootSignature> rootSig;
    ComPtr<ID3D12PipelineState> psoPack;
    ComPtr<ID3D12PipelineState> psoUpAcc;
    ComPtr<ID3D12DescriptorHeap> descHeap;
    UINT descSize = 0;

    // DirectML state
    ComPtr<IDMLDevice> dmlDev;
    ComPtr<IDMLDevice1> dmlDev1;
    ComPtr<IDMLCommandRecorder> dmlRecorder;

    ComPtr<ID3D12Resource> blockInBuf;     // Reused across blocks, sized for block 3: [1][H][W][16] FP16
    ComPtr<ID3D12Resource> pyrBuf[kBlocks]; // Each block's [1][H/(4*s)][W/(4*s)][24] FP16
    ComPtr<ID3D12Resource> tempBuf;        // Shared DirectML temporary buffer

    struct BlockExec {
        ComPtr<IDMLCompiledOperator> compiled;
        ComPtr<ID3D12Resource> persistentBuf;
        ComPtr<IDMLBindingTable> execTable;
        UINT64 persistentSize = 0;
        UINT64 tempSize = 0;
        UINT descCount = 0;
    } blocks[kBlocks];

    // Descriptor heap layout:
    // [0..5]: t0..t5 (img0, img1, pyr0, pyr1, pyr2, pyr3)
    // [6..8]: u0..u2 (blockInBuf, d12Flow, d12Mask)
    // [16..]: DirectML block exec binding tables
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

ID3D11UnorderedAccessView* RifeDirectML::Img0Uav() const { return m->d11Img0Uav.Get(); }
ID3D11UnorderedAccessView* RifeDirectML::Img1Uav() const { return m->d11Img1Uav.Get(); }
ID3D11ShaderResourceView* RifeDirectML::FlowSrv() const { return m->d11FlowSrv.Get(); }
ID3D11ShaderResourceView* RifeDirectML::MaskSrv() const { return m->d11MaskSrv.Get(); }

void RifeDirectML::Shutdown() {
    if (!m) return;
    if (m->d12Queue && m->d12Fence) {
        m->waitD12Cpu();
    }
    for (auto& b : m->blocks) {
        b.execTable.Reset();
        b.persistentBuf.Reset();
        b.compiled.Reset();
    }
    m->tempBuf.Reset();
    for (auto& p : m->pyrBuf) p.Reset();
    m->blockInBuf.Reset();
    m->dmlRecorder.Reset();
    m->dmlDev1.Reset();
    m->dmlDev.Reset();
    m->descHeap.Reset();
    m->psoUpAcc.Reset();
    m->psoPack.Reset();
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

    neuralScale = std::clamp(neuralScale, 0.2f, 1.0f);
    m_netW = std::max(32, static_cast<int>(std::lround(eyeWidth * neuralScale)));
    m_netH = std::max(32, static_cast<int>(std::lround(eyeHeight * neuralScale)));
    m_padW = ((m_netW + 31) / 32) * 32;
    m_padH = ((m_netH + 31) / 32) * 32;

    // 1. Load RIFE 4.4 weights first so missing files fail fast without creating D3D12 resources.
    std::array<ParsedBlockWeights, kBlocks> parsedWeights;
    if (!loadAfxwWeights(weightsPath, parsedWeights, outError)) {
        return false;
    }

    // 2. Query D3D11.4 interfaces and DXGI adapter LUID.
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

    // GPU timing query heap (2 timestamps: start, end)
    D3D12_QUERY_HEAP_DESC qhDesc{};
    qhDesc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhDesc.Count = 2;
    if (SUCCEEDED(m->d12Dev->CreateQueryHeap(&qhDesc, IID_PPV_ARGS(&m->queryHeap)))) {
        m->createBuffer(
            D3D12_HEAP_TYPE_READBACK, 256, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, m->queryReadback
        );
    }

    // 6. Create DirectML device (preferring latest feature level for RDNA 4 WMMA metacommands).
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

    // 7. Create shared D3D11 <-> D3D12 Texture2Ds for side-by-side stereo network inputs/outputs.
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

    // 8. Create D3D12 working buffers for block input (max = block 3: [1][H][W][16] FP16) & pyramid outputs.
    const uint64_t maxBlockInBytes = dmlTensorBytes(1, 16, static_cast<uint32_t>(m_padH), static_cast<uint32_t>(m_padW), 2);
    hr = m->createBuffer(
        D3D12_HEAP_TYPE_DEFAULT,
        maxBlockInBytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        m->blockInBuf
    );
    if (FAILED(hr)) {
        outError = hrError("Create blockInBuf", hr);
        return false;
    }

    for (int b = 0; b < kBlocks; ++b) {
        const uint32_t s = static_cast<uint32_t>(kScale[b]);
        const uint32_t h4 = static_cast<uint32_t>(m_padH) / (4 * s);
        const uint32_t w4 = static_cast<uint32_t>(m_padW) / (4 * s);
        const uint64_t pyrBytes = dmlTensorBytes(1, kLast, h4, w4, 2);
        hr = m->createBuffer(
            D3D12_HEAP_TYPE_DEFAULT,
            pyrBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            m->pyrBuf[b]
        );
        if (FAILED(hr)) {
            outError = hrError("Create pyrBuf", hr);
            return false;
        }
    }

    // 9. Compile D3D12 HLSL compute shaders (CSBlockPack and CSUpAcc).
    {
        D3D12_DESCRIPTOR_RANGE ranges[2]{};
        ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        ranges[0].NumDescriptors = 6; // t0..t5
        ranges[0].BaseShaderRegister = 0;
        ranges[0].OffsetInDescriptorsFromTableStart = 0;

        ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        ranges[1].NumDescriptors = 3; // u0..u2
        ranges[1].BaseShaderRegister = 0;
        ranges[1].OffsetInDescriptorsFromTableStart = 6;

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
                kRifePyramidHlsl,
                std::strlen(kRifePyramidHlsl),
                "rife_pyramid.hlsl",
                nullptr,
                nullptr,
                entry,
                "cs_5_0",
                D3DCOMPILE_OPTIMIZATION_LEVEL3,
                0,
                &csBlob,
                &csErr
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

        if (!compilePso("CSBlockPack", m->psoPack) || !compilePso("CSUpAcc", m->psoUpAcc)) {
            return false;
        }
    }

    // 10. Build 4 fused DirectML graphs (one per IFBlock, batch=1, NHWC FP16, OWNED_BY_DML weights).
    struct LayerUpload {
        ComPtr<ID3D12Resource> wBuf;
        ComPtr<ID3D12Resource> bBuf;
        uint64_t wBytes = 0;
        uint64_t bBytes = 0;
    };
    std::array<std::array<LayerUpload, 11>, kBlocks> uploadHolders;

    UINT totalExecDescs = 0;
    UINT64 maxTempBytes = 0;
    std::vector<IDMLCompiledOperator*> initOpList;

    for (int b = 0; b < kBlocks; ++b) {
        const uint32_t s = static_cast<uint32_t>(kScale[b]);
        uint32_t curH = static_cast<uint32_t>(m_padH) / s;
        uint32_t curW = static_cast<uint32_t>(m_padW) / s;

        std::array<ComPtr<IDMLOperator>, 11> ops;
        std::array<DML_OPERATOR_GRAPH_NODE_DESC, 11> opNodes{};
        std::array<DML_GRAPH_NODE_DESC, 11> nodes{};

        DML_ACTIVATION_LEAKY_RELU_OPERATOR_DESC leakyDesc{};
        leakyDesc.Alpha = kLeakyAlpha;
        DML_OPERATOR_DESC fusedLeaky{};
        fusedLeaky.Type = DML_OPERATOR_ACTIVATION_LEAKY_RELU;
        fusedLeaky.Desc = &leakyDesc;

        // Keep tensor descriptors alive until CreateOperator finishes.
        for (int li = 0; li < 11; ++li) {
            const auto& layer = parsedWeights[b].layers[li];
            const uint32_t inC = static_cast<uint32_t>(layer.inC);
            const uint32_t outC = static_cast<uint32_t>(layer.outC);
            const uint32_t outH = curH / static_cast<uint32_t>(layer.stride);
            const uint32_t outW = curW / static_cast<uint32_t>(layer.stride);

            const UINT inSizes[4] = { 1, inC, curH, curW };
            const UINT inStrides[4] = { curH * curW * inC, 1, curW * inC, inC };
            DML_BUFFER_TENSOR_DESC inBufDesc{};
            inBufDesc.DataType = DML_TENSOR_DATA_TYPE_FLOAT16;
            inBufDesc.Flags = DML_TENSOR_FLAG_NONE;
            inBufDesc.DimensionCount = 4;
            inBufDesc.Sizes = inSizes;
            inBufDesc.Strides = inStrides;
            inBufDesc.TotalTensorSizeInBytes = dmlTensorBytes(1, inC, curH, curW, 2);
            DML_TENSOR_DESC inDesc{ DML_TENSOR_TYPE_BUFFER, &inBufDesc };

            // KRSC weight layout matches rife44.afxw directly!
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

            const UINT outSizes[4] = { 1, outC, outH, outW };
            const UINT outStrides[4] = { outH * outW * outC, 1, outW * outC, outC };
            DML_BUFFER_TENSOR_DESC outBufDesc{};
            outBufDesc.DataType = DML_TENSOR_DATA_TYPE_FLOAT16;
            outBufDesc.Flags = DML_TENSOR_FLAG_NONE;
            outBufDesc.DimensionCount = 4;
            outBufDesc.Sizes = outSizes;
            outBufDesc.Strides = outStrides;
            outBufDesc.TotalTensorSizeInBytes = dmlTensorBytes(1, outC, outH, outW, 2);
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
            hr = m->dmlDev->CreateOperator(&opDesc, IID_PPV_ARGS(&ops[li]));
            if (FAILED(hr)) {
                outError = hrError("DirectML CreateOperator(Conv)", hr);
                return false;
            }

            opNodes[li].Operator = ops[li].Get();
            nodes[li].Type = DML_GRAPH_NODE_TYPE_OPERATOR;
            nodes[li].Desc = &opNodes[li];

            // Stage weight & bias in UPLOAD buffers for DML InitializeOperator.
            auto& up = uploadHolders[b][li];
            up.wBytes = wBufDesc.TotalTensorSizeInBytes;
            up.bBytes = bBufDesc.TotalTensorSizeInBytes;
            if (FAILED(hr = m->createBuffer(
                           D3D12_HEAP_TYPE_UPLOAD, up.wBytes, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_GENERIC_READ, up.wBuf))
                || FAILED(hr = m->createBuffer(
                           D3D12_HEAP_TYPE_UPLOAD, up.bBytes, D3D12_RESOURCE_FLAG_NONE,
                           D3D12_RESOURCE_STATE_GENERIC_READ, up.bBuf))) {
                outError = hrError("Create weight upload buffers", hr);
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

            curH = outH;
            curW = outW;
        }

        // Graph edges:
        // Graph input 0 -> node 0 input 0 (runtime activation)
        // Graph inputs 1 + 2*li -> node li input 1 (weight, OWNED_BY_DML)
        // Graph inputs 2 + 2*li -> node li input 2 (bias, OWNED_BY_DML)
        std::array<DML_INPUT_GRAPH_EDGE_DESC, 23> inEdgeDescs{};
        std::array<DML_GRAPH_EDGE_DESC, 23> inEdges{};
        inEdgeDescs[0].GraphInputIndex = 0;
        inEdgeDescs[0].ToNodeIndex = 0;
        inEdgeDescs[0].ToNodeInputIndex = 0;
        inEdges[0] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[0] };

        for (int li = 0; li < 11; ++li) {
            const int ew = 1 + 2 * li;
            inEdgeDescs[ew].GraphInputIndex = static_cast<UINT>(ew);
            inEdgeDescs[ew].ToNodeIndex = static_cast<UINT>(li);
            inEdgeDescs[ew].ToNodeInputIndex = 1;
            inEdges[ew] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[ew] };

            const int eb = 2 + 2 * li;
            inEdgeDescs[eb].GraphInputIndex = static_cast<UINT>(eb);
            inEdgeDescs[eb].ToNodeIndex = static_cast<UINT>(li);
            inEdgeDescs[eb].ToNodeInputIndex = 2;
            inEdges[eb] = { DML_GRAPH_EDGE_TYPE_INPUT, &inEdgeDescs[eb] };
        }

        std::array<DML_INTERMEDIATE_GRAPH_EDGE_DESC, 10> midEdgeDescs{};
        std::array<DML_GRAPH_EDGE_DESC, 10> midEdges{};
        for (int li = 0; li < 10; ++li) {
            midEdgeDescs[li].FromNodeIndex = static_cast<UINT>(li);
            midEdgeDescs[li].FromNodeOutputIndex = 0;
            midEdgeDescs[li].ToNodeIndex = static_cast<UINT>(li + 1);
            midEdgeDescs[li].ToNodeInputIndex = 0;
            midEdges[li] = { DML_GRAPH_EDGE_TYPE_INTERMEDIATE, &midEdgeDescs[li] };
        }

        DML_OUTPUT_GRAPH_EDGE_DESC outEdgeDesc{};
        outEdgeDesc.FromNodeIndex = 10;
        outEdgeDesc.FromNodeOutputIndex = 0;
        outEdgeDesc.GraphOutputIndex = 0;
        DML_GRAPH_EDGE_DESC outEdge{ DML_GRAPH_EDGE_TYPE_OUTPUT, &outEdgeDesc };

        DML_GRAPH_DESC graphDesc{};
        graphDesc.InputCount = 23;
        graphDesc.OutputCount = 1;
        graphDesc.NodeCount = static_cast<UINT>(nodes.size());
        graphDesc.Nodes = nodes.data();
        graphDesc.InputEdgeCount = static_cast<UINT>(inEdges.size());
        graphDesc.InputEdges = inEdges.data();
        graphDesc.OutputEdgeCount = 1;
        graphDesc.OutputEdges = &outEdge;
        graphDesc.IntermediateEdgeCount = static_cast<UINT>(midEdges.size());
        graphDesc.IntermediateEdges = midEdges.data();

        hr = m->dmlDev1->CompileGraph(
            &graphDesc,
            DML_EXECUTION_FLAG_ALLOW_HALF_PRECISION_COMPUTATION,
            IID_PPV_ARGS(&m->blocks[b].compiled)
        );
        if (FAILED(hr)) {
            outError = hrError("DirectML CompileGraph", hr);
            return false;
        }

        const auto bp = m->blocks[b].compiled->GetBindingProperties();
        m->blocks[b].persistentSize = bp.PersistentResourceSize;
        m->blocks[b].tempSize = bp.TemporaryResourceSize;
        m->blocks[b].descCount = bp.RequiredDescriptorCount;
        totalExecDescs += bp.RequiredDescriptorCount;
        maxTempBytes = std::max(maxTempBytes, bp.TemporaryResourceSize);

        if (bp.PersistentResourceSize > 0) {
            hr = m->createBuffer(
                D3D12_HEAP_TYPE_DEFAULT,
                bp.PersistentResourceSize,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                m->blocks[b].persistentBuf
            );
            if (FAILED(hr)) {
                outError = hrError("Create DirectML persistentBuf", hr);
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
            D3D12_HEAP_TYPE_DEFAULT,
            maxTempBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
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

    // Populate shader descriptor table [0..8]
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC texSrv{};
        texSrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        texSrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        texSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        texSrv.Texture2D.MipLevels = 1;
        m->d12Dev->CreateShaderResourceView(m->d12Img0.Get(), &texSrv, cpuHandleAt(0));
        m->d12Dev->CreateShaderResourceView(m->d12Img1.Get(), &texSrv, cpuHandleAt(1));

        for (int b = 0; b < kBlocks; ++b) {
            D3D12_SHADER_RESOURCE_VIEW_DESC rawSrv{};
            rawSrv.Format = DXGI_FORMAT_R32_TYPELESS;
            rawSrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            rawSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            rawSrv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            rawSrv.Buffer.NumElements = static_cast<UINT>(m->pyrBuf[b]->GetDesc().Width / 4);
            m->d12Dev->CreateShaderResourceView(m->pyrBuf[b].Get(), &rawSrv, cpuHandleAt(2 + b));
        }

        D3D12_UNORDERED_ACCESS_VIEW_DESC rawUav{};
        rawUav.Format = DXGI_FORMAT_R32_TYPELESS;
        rawUav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        rawUav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        rawUav.Buffer.NumElements = static_cast<UINT>(m->blockInBuf->GetDesc().Width / 4);
        m->d12Dev->CreateUnorderedAccessView(m->blockInBuf.Get(), nullptr, &rawUav, cpuHandleAt(6));

        D3D12_UNORDERED_ACCESS_VIEW_DESC flowUav{};
        flowUav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        flowUav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        m->d12Dev->CreateUnorderedAccessView(m->d12Flow.Get(), nullptr, &flowUav, cpuHandleAt(7));

        D3D12_UNORDERED_ACCESS_VIEW_DESC maskUav{};
        maskUav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        maskUav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        m->d12Dev->CreateUnorderedAccessView(m->d12Mask.Get(), nullptr, &maskUav, cpuHandleAt(8));
    }

    // 12. Record & execute DirectML initialization (uploads & pre-swizzles all weights into persistentBuf).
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

        // Bind input arrays (one DML_BUFFER_ARRAY_BINDING per compiled graph: 23 inputs, index 0 = None, 1..22 = W/b)
        std::array<std::array<DML_BUFFER_BINDING, 23>, kBlocks> allInBinds{};
        std::array<DML_BUFFER_ARRAY_BINDING, kBlocks> arrBinds{};
        std::array<DML_BINDING_DESC, kBlocks> initInputDescs{};
        std::array<DML_BUFFER_BINDING, kBlocks> persistBinds{};
        std::array<DML_BINDING_DESC, kBlocks> initOutputDescs{};

        for (int b = 0; b < kBlocks; ++b) {
            allInBinds[b][0] = { nullptr, 0, 0 }; // Runtime activation input
            for (int li = 0; li < 11; ++li) {
                allInBinds[b][1 + 2 * li] = { uploadHolders[b][li].wBuf.Get(), 0, uploadHolders[b][li].wBytes };
                allInBinds[b][2 + 2 * li] = { uploadHolders[b][li].bBuf.Get(), 0, uploadHolders[b][li].bBytes };
            }
            arrBinds[b].BindingCount = 23;
            arrBinds[b].Bindings = allInBinds[b].data();
            initInputDescs[b] = { DML_BINDING_TYPE_BUFFER_ARRAY, &arrBinds[b] };

            if (m->blocks[b].persistentSize > 0) {
                persistBinds[b] = { m->blocks[b].persistentBuf.Get(), 0, m->blocks[b].persistentSize };
                initOutputDescs[b] = { DML_BINDING_TYPE_BUFFER, &persistBinds[b] };
            } else {
                initOutputDescs[b] = { DML_BINDING_TYPE_NONE, nullptr };
            }
        }

        initTable->BindInputs(kBlocks, initInputDescs.data());
        initTable->BindOutputs(kBlocks, initOutputDescs.data());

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

    // 13. Pre-create persistent execution binding tables for all 4 blocks.
    UINT curDesc = Impl::kDmlDescBase;
    for (int b = 0; b < kBlocks; ++b) {
        auto& blk = m->blocks[b];
        DML_BINDING_TABLE_DESC btDesc{};
        btDesc.Dispatchable = blk.compiled.Get();
        btDesc.CPUDescriptorHandle = cpuHandleAt(curDesc);
        btDesc.GPUDescriptorHandle = gpuHandleAt(curDesc);
        btDesc.SizeInDescriptors = blk.descCount;
        curDesc += blk.descCount;

        hr = m->dmlDev->CreateBindingTable(&btDesc, IID_PPV_ARGS(&blk.execTable));
        if (FAILED(hr)) {
            outError = hrError("CreateBindingTable(Exec)", hr);
            return false;
        }

        if (blk.persistentSize > 0) {
            DML_BUFFER_BINDING pb{ blk.persistentBuf.Get(), 0, blk.persistentSize };
            DML_BINDING_DESC pd{ DML_BINDING_TYPE_BUFFER, &pb };
            blk.execTable->BindPersistentResource(&pd);
        }
        if (blk.tempSize > 0) {
            DML_BUFFER_BINDING tb{ m->tempBuf.Get(), 0, blk.tempSize };
            DML_BINDING_DESC td{ DML_BINDING_TYPE_BUFFER, &tb };
            blk.execTable->BindTemporaryResource(&td);
        }

        const uint32_t s = static_cast<uint32_t>(kScale[b]);
        const uint32_t sh = static_cast<uint32_t>(m_padH) / s;
        const uint32_t sw = static_cast<uint32_t>(m_padW) / s;
        const uint64_t inBytes = dmlTensorBytes(1, static_cast<uint32_t>(kInPad[b]), sh, sw, 2);
        const uint64_t outBytes = dmlTensorBytes(1, kLast, sh / 4, sw / 4, 2);

        std::array<DML_BINDING_DESC, 23> execIn{};
        DML_BUFFER_BINDING inBind{ m->blockInBuf.Get(), 0, inBytes };
        execIn[0] = { DML_BINDING_TYPE_BUFFER, &inBind };
        for (int i = 1; i < 23; ++i) {
            execIn[i] = { DML_BINDING_TYPE_NONE, nullptr }; // OWNED_BY_DML
        }
        DML_BUFFER_BINDING outBind{ m->pyrBuf[b].Get(), 0, outBytes };
        DML_BINDING_DESC execOut{ DML_BINDING_TYPE_BUFFER, &outBind };

        blk.execTable->BindInputs(23, execIn.data());
        blk.execTable->BindOutputs(1, &execOut);
    }

    char adapterName[128] = "";
    WideCharToMultiByte(CP_UTF8, 0, adapterDesc.Description, -1, adapterName, sizeof(adapterName), nullptr, nullptr);
    std::snprintf(
        m_stats.info,
        sizeof(m_stats.info),
        "RIFE 4.4 DirectML FP16 (%dx%d net / %dx%d pad per eye) on %s",
        m_netW,
        m_netH,
        m_padW,
        m_padH,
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

    // 1. Signal from D3D11 -> D3D12 so D3D12 waits for D3D11 CSPrep writes to sharedImg0/1.
    const uint64_t d11DoneVal = ++m->fenceValue;
    HRESULT hr = m->d11Ctx4->Signal(m->d11Fence.Get(), d11DoneVal);
    if (FAILED(hr)) {
        m_stats.failures++;
        outError = hrError("D3D11 Signal shared fence", hr);
        return false;
    }
    m->d11Ctx4->Flush();

    // Wait for previous D3D12 command list execution before resetting allocator (already done in practice).
    if (m->d12Fence->GetCompletedValue() < m->fenceValue - 1) {
        m->d12Fence->SetEventOnCompletion(m->fenceValue - 1, m->cpuFenceEvent.value);
        WaitForSingleObject(m->cpuFenceEvent.value, 500);
    }

    // Collect GPU timing from previous completed run if available.
    if (m->queryReadback && m->gpuTimestampFreq > 0 && m_stats.runs > 0) {
        uint64_t* ts = nullptr;
        D3D12_RANGE readRange{ 0, 16 };
        if (SUCCEEDED(m->queryReadback->Map(0, &readRange, reinterpret_cast<void**>(&ts)))) {
            if (ts[1] > ts[0]) {
                const float ms = static_cast<float>(
                    static_cast<double>(ts[1] - ts[0]) * 1000.0 / static_cast<double>(m->gpuTimestampFreq)
                );
                m_stats.lastGpuMs = ms;
                m->gpuMsSum += ms;
                m->gpuMsSamples++;
                m_stats.avgGpuMs = static_cast<float>(m->gpuMsSum / static_cast<double>(m->gpuMsSamples));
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

    // Transition shared textures from COMMON into D3D12 usage states.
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

    // Run left eye (eye=0) and right eye (eye=1) sequentially with batch=1
    // (avoids DirectML's batch=2 metacommand cliff on RDNA 4 at >= 832x832).
    const D3D12_GPU_DESCRIPTOR_HANDLE shaderTableGpu = m->descHeap->GetGPUDescriptorHandleForHeapStart();
    for (int eye = 0; eye < 2; ++eye) {
        const uint32_t eyeOffsetX = static_cast<uint32_t>(eye * m_padW);

        for (int b = 0; b < kBlocks; ++b) {
            const uint32_t s = static_cast<uint32_t>(kScale[b]);
            const uint32_t sw = static_cast<uint32_t>(m_padW) / s;
            const uint32_t sh = static_cast<uint32_t>(m_padH) / s;

            // Transition pyrBuf[0..b-1] to SRV before CSBlockPack, or leave UAV?
            // Keep pyrBuf in NON_PIXEL_SHADER_RESOURCE during pack, UNORDERED_ACCESS during DML dispatch.
            if (b > 0) {
                D3D12_RESOURCE_BARRIER toSrv{};
                toSrv.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                toSrv.Transition.pResource = m->pyrBuf[b - 1].Get();
                toSrv.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                toSrv.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                toSrv.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                cmd->ResourceBarrier(1, &toSrv);
            }

            RifeCbData cb{};
            cb.W = static_cast<uint32_t>(m_padW);
            cb.H = static_cast<uint32_t>(m_padH);
            cb.w = sw;
            cb.h = sh;
            cb.blockIdx = static_cast<uint32_t>(b);
            cb.scale = s;
            cb.eyeOffsetX = eyeOffsetX;
            cb.tVal = t;

            cmd->SetComputeRootSignature(m->rootSig.Get());
            cmd->SetPipelineState(m->psoPack.Get());
            cmd->SetComputeRoot32BitConstants(0, sizeof(cb) / 4, &cb, 0);
            cmd->SetComputeRootDescriptorTable(1, shaderTableGpu);
            cmd->Dispatch((sw + 15) / 16, (sh + 7) / 8, 1);
            uavBarrier();

            // Dispatch fused DirectML graph for block b
            m->dmlRecorder->RecordDispatch(cmd, m->blocks[b].compiled.Get(), m->blocks[b].execTable.Get());
            // Re-bind our descriptor heap after DirectML dispatch (DML may change root sig/PSO).
            cmd->SetDescriptorHeaps(1, heaps);
            uavBarrier();
        }

        // Transition pyrBuf[3] to SRV so CSUpAcc can read all 4 levels.
        {
            D3D12_RESOURCE_BARRIER toSrv{};
            toSrv.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            toSrv.Transition.pResource = m->pyrBuf[3].Get();
            toSrv.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            toSrv.Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            toSrv.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            cmd->ResourceBarrier(1, &toSrv);
        }

        RifeCbData upCb{};
        upCb.W = static_cast<uint32_t>(m_padW);
        upCb.H = static_cast<uint32_t>(m_padH);
        upCb.w = static_cast<uint32_t>(m_padW);
        upCb.h = static_cast<uint32_t>(m_padH);
        upCb.blockIdx = 4;
        upCb.scale = 1;
        upCb.eyeOffsetX = eyeOffsetX;
        upCb.tVal = t;

        cmd->SetComputeRootSignature(m->rootSig.Get());
        cmd->SetPipelineState(m->psoUpAcc.Get());
        cmd->SetComputeRoot32BitConstants(0, sizeof(upCb) / 4, &upCb, 0);
        cmd->SetComputeRootDescriptorTable(1, shaderTableGpu);
        cmd->Dispatch((upCb.W + 15) / 16, (upCb.H + 7) / 8, 1);

        // Transition all 4 pyrBuf back to UNORDERED_ACCESS for the next eye / next frame.
        {
            D3D12_RESOURCE_BARRIER toUav[kBlocks]{};
            for (int b = 0; b < kBlocks; ++b) {
                toUav[b].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                toUav[b].Transition.pResource = m->pyrBuf[b].Get();
                toUav[b].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                toUav[b].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                toUav[b].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            }
            cmd->ResourceBarrier(kBlocks, toUav);
        }
    }

    if (m->queryHeap && m->queryReadback) {
        cmd->EndQuery(m->queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
        cmd->ResolveQueryData(m->queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, m->queryReadback.Get(), 0);
    }

    // Return shared textures to COMMON before signaling D3D11.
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

    // 2. GPU wait for D3D11, execute D3D12 RIFE, signal D3D12 -> D3D11.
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
    m->waitD12Cpu();
    return true;
}

} // namespace alvr_rife
