#include "RifeHipRdna4.h"
#include "RifeRdna4Hsaco.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <d3d11_4.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace alvr_rife {
namespace {

using Microsoft::WRL::ComPtr;

constexpr int kMaxBlocks = 6;
constexpr int kConvBlock = 8;
constexpr float kActScale = 0.25f;      // FP8 activation scale: range [-110, +110], step ~0.0005
constexpr float kInvActScale = 4.0f;

struct AfxwV2Header {
    char magic[8];
    uint32_t version;
    uint32_t model;
    uint32_t blocks;
    uint32_t convblock;
    uint32_t headMidC;
    uint32_t headOutC;
    uint32_t alignPx;
    uint32_t flags;
    uint32_t c[kMaxBlocks];
    uint32_t inPad[kMaxBlocks];
    uint32_t scale[kMaxBlocks];
    uint32_t lastOut[kMaxBlocks];
    uint64_t payload;
    uint8_t sourceSha256[32];
};
static_assert(sizeof(AfxwV2Header) == 176, "AFXRIFE2 header must be 176 bytes");

// Minimal HIP runtime ABI (dynamically loaded from System32\amdhip64_7.dll).
typedef int hipError_t;
typedef void* hipModule_t;
typedef void* hipFunction_t;
typedef void* hipStream_t;
typedef void* hipEvent_t;
typedef void* hipGraph_t;
typedef void* hipGraphExec_t;
typedef void* hipExternalMemory_t;
typedef void* hipExternalSemaphore_t;

struct hipExternalMemoryHandleDesc {
    int type;
    union {
        int fd;
        struct { void* handle; const void* name; } win32;
        const void* nvSciBufObject;
    } handle;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};
struct hipExternalMemoryBufferDesc {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};
struct hipExternalSemaphoreHandleDesc {
    int type;
    union {
        int fd;
        struct { void* handle; const void* name; } win32;
        const void* NvSciSyncObj;
    } handle;
    unsigned int flags;
    unsigned int reserved[16];
};
struct hipExternalSemaphoreSignalParams {
    struct {
        struct { unsigned long long value; } fence;
        union { void* fence; unsigned long long reserved; } nvSciSync;
        struct { unsigned long long key; } keyedMutex;
        unsigned int reserved[12];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};
struct hipExternalSemaphoreWaitParams {
    struct {
        struct { unsigned long long value; } fence;
        union { void* fence; unsigned long long reserved; } nvSciSync;
        struct { unsigned long long key; unsigned int timeoutMs; } keyedMutex;
        unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

struct HipApi {
    hipError_t (*hipInit)(unsigned int) = nullptr;
    hipError_t (*hipGetDeviceCount)(int*) = nullptr;
    hipError_t (*hipSetDevice)(int) = nullptr;
    hipError_t (*hipDeviceGetName)(char*, int, int) = nullptr;
    hipError_t (*hipModuleLoadData)(hipModule_t*, const void*) = nullptr;
    hipError_t (*hipModuleUnload)(hipModule_t) = nullptr;
    hipError_t (*hipModuleGetFunction)(hipFunction_t*, hipModule_t, const char*) = nullptr;
    hipError_t (*hipModuleLaunchKernel)(
        hipFunction_t, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
        unsigned, hipStream_t, void**, void**
    ) = nullptr;
    hipError_t (*hipMalloc)(void**, size_t) = nullptr;
    hipError_t (*hipFree)(void*) = nullptr;
    hipError_t (*hipMemcpyHtoD)(void*, const void*, size_t) = nullptr;
    hipError_t (*hipMemcpyHtoDAsync)(void*, const void*, size_t, hipStream_t) = nullptr;
    hipError_t (*hipStreamCreateWithFlags)(hipStream_t*, unsigned int) = nullptr;
    hipError_t (*hipStreamDestroy)(hipStream_t) = nullptr;
    hipError_t (*hipStreamSynchronize)(hipStream_t) = nullptr;
    hipError_t (*hipEventCreate)(hipEvent_t*) = nullptr;
    hipError_t (*hipEventDestroy)(hipEvent_t) = nullptr;
    hipError_t (*hipEventRecord)(hipEvent_t, hipStream_t) = nullptr;
    hipError_t (*hipEventQuery)(hipEvent_t) = nullptr;
    hipError_t (*hipEventElapsedTime)(float*, hipEvent_t, hipEvent_t) = nullptr;
    hipError_t (*hipStreamBeginCapture)(hipStream_t, int) = nullptr;
    hipError_t (*hipStreamEndCapture)(hipStream_t, hipGraph_t*) = nullptr;
    hipError_t (*hipGraphInstantiate)(hipGraphExec_t*, hipGraph_t, void*, char*, size_t) = nullptr;
    hipError_t (*hipGraphDestroy)(hipGraph_t) = nullptr;
    hipError_t (*hipGraphExecDestroy)(hipGraphExec_t) = nullptr;
    hipError_t (*hipGraphLaunch)(hipGraphExec_t, hipStream_t) = nullptr;
    hipError_t (*hipImportExternalMemory)(hipExternalMemory_t*, const hipExternalMemoryHandleDesc*) = nullptr;
    hipError_t (*hipDestroyExternalMemory)(hipExternalMemory_t) = nullptr;
    hipError_t (*hipExternalMemoryGetMappedBuffer)(void**, hipExternalMemory_t, const hipExternalMemoryBufferDesc*) = nullptr;
    hipError_t (*hipImportExternalSemaphore)(hipExternalSemaphore_t*, const hipExternalSemaphoreHandleDesc*) = nullptr;
    hipError_t (*hipDestroyExternalSemaphore)(hipExternalSemaphore_t) = nullptr;
    hipError_t (*hipWaitExternalSemaphoresAsync)(const hipExternalSemaphore_t*, const hipExternalSemaphoreWaitParams*, unsigned int, hipStream_t) = nullptr;
    hipError_t (*hipSignalExternalSemaphoresAsync)(const hipExternalSemaphore_t*, const hipExternalSemaphoreSignalParams*, unsigned int, hipStream_t) = nullptr;

    bool load(HMODULE h, std::string& missing) {
#define LOAD_FN(fn) fn = reinterpret_cast<decltype(fn)>(GetProcAddress(h, #fn)); if (!fn) { missing = #fn; return false; }
        LOAD_FN(hipInit);
        LOAD_FN(hipGetDeviceCount);
        LOAD_FN(hipSetDevice);
        LOAD_FN(hipDeviceGetName);
        LOAD_FN(hipModuleLoadData);
        LOAD_FN(hipModuleUnload);
        LOAD_FN(hipModuleGetFunction);
        LOAD_FN(hipModuleLaunchKernel);
        LOAD_FN(hipMalloc);
        LOAD_FN(hipFree);
        LOAD_FN(hipMemcpyHtoD);
        LOAD_FN(hipMemcpyHtoDAsync);
        LOAD_FN(hipStreamCreateWithFlags);
        LOAD_FN(hipStreamDestroy);
        LOAD_FN(hipStreamSynchronize);
        LOAD_FN(hipEventCreate);
        LOAD_FN(hipEventDestroy);
        LOAD_FN(hipEventRecord);
        LOAD_FN(hipEventQuery);
        LOAD_FN(hipEventElapsedTime);
        LOAD_FN(hipStreamBeginCapture);
        LOAD_FN(hipStreamEndCapture);
        LOAD_FN(hipGraphInstantiate);
        LOAD_FN(hipGraphDestroy);
        LOAD_FN(hipGraphExecDestroy);
        LOAD_FN(hipGraphLaunch);
        LOAD_FN(hipImportExternalMemory);
        LOAD_FN(hipDestroyExternalMemory);
        LOAD_FN(hipExternalMemoryGetMappedBuffer);
        LOAD_FN(hipImportExternalSemaphore);
        LOAD_FN(hipDestroyExternalSemaphore);
        LOAD_FN(hipWaitExternalSemaphoresAsync);
        LOAD_FN(hipSignalExternalSemaphoresAsync);
#undef LOAD_FN
        return true;
    }
};

using PfnD3D12CreateDevice = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);

uint64_t alignUp(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

float halfToFloat(uint16_t h) {
    uint32_t s = (uint32_t(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// Round float to OCP FP8 E4M3 (bias=7, max finite 448.0, 0x7F/0xFF reserved for NaN).
uint8_t floatToE4M3(float v) {
    if (!std::isfinite(v) || v == 0.0f) return 0;
    uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
    v = std::fabs(v);
    if (v >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (v < 0.001953125f * 0.5f) return sign; // < 2^-10
    if (v < 0.015625f) {
        // Subnormal: i / 512, i in 1..7
        int i = static_cast<int>(std::lround(v * 512.0f));
        if (i <= 0) return sign;
        if (i >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(i));
    }
    int exp = 0;
    float mant = std::frexpf(v, &exp); // v = mant * 2^exp, mant in [0.5, 1)
    int e = exp - 1 + 7;
    int m = static_cast<int>(std::lround((mant * 2.0f - 1.0f) * 8.0f));
    if (m >= 8) { m = 0; e += 1; }
    if (e >= 15 && m >= 7) return static_cast<uint8_t>(sign | 0x7Eu);
    return static_cast<uint8_t>(sign | (e << 3) | (m & 7));
}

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
    std::array<ParsedConvLayer, 4> head;
    std::vector<std::array<ParsedConvLayer, 11>> blocks;
};

bool loadAfxwV2Weights(const wchar_t* path, ParsedModelWeights& outModel, std::string& outError) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { outError = "Cannot open RIFE weights file"; return false; }
    const auto fileSize = static_cast<size_t>(f.tellg());
    if (fileSize < sizeof(AfxwV2Header) + 4) { outError = "RIFE weights file too small"; return false; }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(fileSize);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(fileSize))) {
        outError = "Failed reading RIFE weights file";
        return false;
    }

    AfxwV2Header hdr{};
    std::memcpy(&hdr, bytes.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "AFXRIFE2", 8) != 0 || hdr.version != 300
        || (hdr.flags & 0x4u) == 0u || hdr.blocks == 0 || hdr.blocks > 5
        || hdr.convblock != kConvBlock || hdr.headMidC != 16 || hdr.headOutC != 4) {
        outError = "RifeHipRdna4 requires AFXRIFE2 v300 weights with folded ResConv identity";
        return false;
    }
    if (sizeof(AfxwV2Header) + hdr.payload != fileSize || hdr.payload < 4) {
        outError = "AFXRIFE2 payload size mismatch";
        return false;
    }

    const uint8_t* payload = bytes.data() + sizeof(AfxwV2Header);
    const size_t payloadNoCrc = static_cast<size_t>(hdr.payload - 4);
    uint32_t crc = 2166136261u;
    for (size_t i = 0; i < payloadNoCrc; ++i) crc = (crc ^ payload[i]) * 16777619u;
    uint32_t expectedCrc = 0;
    std::memcpy(&expectedCrc, payload + payloadNoCrc, 4);
    if (crc != expectedCrc) { outError = "AFXRIFE2 checksum mismatch"; return false; }

    size_t off = 0;
    auto readBytes = [&](void* dst, size_t n) -> bool {
        if (off + n > payloadNoCrc) return false;
        std::memcpy(dst, payload + off, n);
        off += n;
        return true;
    };
    auto readFp16Conv = [&](ParsedConvLayer& dst, int k, int c, int stride, bool leaky) -> bool {
        dst.outC = k; dst.inC = c; dst.stride = stride; dst.leaky = leaky;
        const size_t wCount = static_cast<size_t>(k) * 9 * c;
        dst.weightFp16.resize(wCount);
        dst.biasFp16.resize(static_cast<size_t>(k));
        return readBytes(dst.weightFp16.data(), wCount * 2)
            && readBytes(dst.biasFp16.data(), static_cast<size_t>(k) * 2);
    };

    outModel.hdr = hdr;
    if (!readFp16Conv(outModel.head[0], 16, 4, 2, true)
        || !readFp16Conv(outModel.head[1], 16, 16, 1, true)
        || !readFp16Conv(outModel.head[2], 16, 16, 1, true)
        || !readFp16Conv(outModel.head[3], 16, 16, 1, false)) {
        outError = "Truncated Head weights";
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
            outError = "Truncated conv0 weights";
            return false;
        }
        for (int k = 0; k < kConvBlock; ++k) {
            if (!readFp16Conv(blk[2 + k], c, c, 1, true)) {
                outError = "Truncated convblock weights";
                return false;
            }
        }
        if (!readFp16Conv(blk[10], lastOut, c, 1, false)) {
            outError = "Truncated lastconv weights";
            return false;
        }
    }
    return off == payloadNoCrc;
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

struct UniqueHandle {
    HANDLE value = nullptr;
    ~UniqueHandle() {
        if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value);
    }
};

} // namespace

struct RifeHipRdna4::Impl {
    HMODULE d3d12Dll = nullptr;
    HMODULE hipDll = nullptr;
    HipApi hip;

    AfxwV2Header modelHdr{};
    bool useFp8Convblock = true;

    ComPtr<ID3D11Device5> d11Dev5;
    ComPtr<ID3D11DeviceContext4> d11Ctx4;
    ComPtr<ID3D11Fence> d11Fence;

    ComPtr<ID3D12Device> d12Dev;
    ComPtr<ID3D12CommandQueue> d12Queue;
    ComPtr<ID3D12CommandAllocator> d12CopyInAlloc;
    ComPtr<ID3D12GraphicsCommandList> d12CopyInList;
    ComPtr<ID3D12CommandAllocator> d12CopyOutAlloc;
    ComPtr<ID3D12GraphicsCommandList> d12CopyOutList;
    ComPtr<ID3D12Fence> d12Fence;
    UniqueHandle cpuFenceEvent;
    uint64_t fenceValue = 0;

    // Shared D3D11 <-> D3D12 Texture2Ds (for RifeFrameGen views)
    ComPtr<ID3D12Resource> d12Img0, d12Img1, d12Flow, d12Mask;
    ComPtr<ID3D11Texture2D> d11Img0, d11Img1, d11Flow, d11Mask;
    ComPtr<ID3D11UnorderedAccessView> d11Img0Uav, d11Img1Uav;
    ComPtr<ID3D11ShaderResourceView> d11FlowSrv, d11MaskSrv;

    // Shared D3D12 <-> HIP Linear Buffers (row-major RGBA16F)
    uint32_t rowPitchBytes = 0;
    uint32_t rowPitchHalfs = 0;
    uint64_t linearBufBytes = 0;
    ComPtr<ID3D12Resource> d12BufImg0, d12BufImg1, d12BufFlow, d12BufMask;
    hipExternalMemory_t extImg0 = nullptr, extImg1 = nullptr, extFlow = nullptr, extMask = nullptr;
    void *dImg0 = nullptr, *dImg1 = nullptr, *dFlow = nullptr, *dMask = nullptr;
    hipExternalSemaphore_t extSem = nullptr;

    // HIP runtime objects
    hipStream_t stream = nullptr;
    hipModule_t mod = nullptr;
    hipFunction_t fnHeadCnn0 = nullptr;
    hipFunction_t fnHeadUnpack = nullptr;
    hipFunction_t fnConvF16M16 = nullptr;
    hipFunction_t fnConvF16M64 = nullptr;
    hipFunction_t fnConvLast4Tap = nullptr;
    hipFunction_t fnConvFp8Small = nullptr;
    hipFunction_t fnConvFp8M32 = nullptr;
    hipFunction_t fnConvFp8M64 = nullptr;
    hipFunction_t fnBlockPack = nullptr;
    hipFunction_t fnUpAcc = nullptr;

    hipGraph_t graph = nullptr;
    hipGraphExec_t graphExec = nullptr;
    hipEvent_t evStart = nullptr;
    hipEvent_t evEnd = nullptr;
    bool evPending = false;
    double gpuMsSum = 0.0;
    uint64_t gpuMsSamples = 0;

    // Device allocations (tracked in allocs for clean shutdown)
    std::vector<void*> allocs;
    void* d_tVal = nullptr;
    void* d_f0 = nullptr;
    void* d_f1 = nullptr;
    void* d_blockIn = nullptr;
    void* d_actA = nullptr;
    void* d_actB = nullptr;
    void* d_pyr[kMaxBlocks]{};

    void* hipAlloc(size_t bytes) {
        void* p = nullptr;
        if (hip.hipMalloc(&p, std::max<size_t>(256, bytes)) != 0 || !p) return nullptr;
        allocs.push_back(p);
        return p;
    }

    HRESULT createSharedTex2D(
        UINT w, UINT h,
        ComPtr<ID3D12Resource>& outD12,
        ComPtr<ID3D11Texture2D>& outD11
    ) {
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = w; rd.Height = h; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
            | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
        HRESULT hr = d12Dev->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&outD12)
        );
        if (FAILED(hr)) return hr;
        UniqueHandle hShare;
        hr = d12Dev->CreateSharedHandle(outD12.Get(), nullptr, GENERIC_ALL, nullptr, &hShare.value);
        if (FAILED(hr)) return hr;
        return d11Dev5->OpenSharedResource1(hShare.value, IID_PPV_ARGS(&outD11));
    }

    bool createSharedLinearBuf(
        uint64_t bytes,
        ComPtr<ID3D12Resource>& outD12,
        hipExternalMemory_t& outExt,
        void*& outPtr,
        std::string& outErr
    ) {
        const uint64_t bufBytes = alignUp(bytes, 65536u);
        D3D12_HEAP_PROPERTIES hp{}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bufBytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        rd.Flags = D3D12_RESOURCE_FLAG_NONE;
        D3D12_RESOURCE_ALLOCATION_INFO ai = d12Dev->GetResourceAllocationInfo(0, 1, &rd);
        HRESULT hr = d12Dev->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&outD12)
        );
        if (FAILED(hr)) {
            char b[128]; std::snprintf(b, sizeof(b), "CreateCommittedResource(buf %llu) hr=0x%08X", (unsigned long long)bufBytes, (unsigned)hr);
            outErr = b;
            return false;
        }
        UniqueHandle hShare;
        hr = d12Dev->CreateSharedHandle(outD12.Get(), nullptr, GENERIC_ALL, nullptr, &hShare.value);
        if (FAILED(hr)) {
            char b[128]; std::snprintf(b, sizeof(b), "CreateSharedHandle(buf) hr=0x%08X", (unsigned)hr);
            outErr = b;
            return false;
        }
        hipExternalMemoryHandleDesc emd{};
        emd.type = 5; // hipExternalMemoryHandleTypeD3D12Resource
        emd.handle.win32.handle = hShare.value;
        emd.size = ai.SizeInBytes;
        emd.flags = 1; // dedicated
        int eImp = hip.hipImportExternalMemory(&outExt, &emd);
        if (eImp != 0) {
            char b[128]; std::snprintf(b, sizeof(b), "hipImportExternalMemory(alloc=%llu) err=%d", (unsigned long long)ai.SizeInBytes, eImp);
            outErr = b;
            return false;
        }
        hipExternalMemoryBufferDesc mbd{};
        mbd.offset = 0; mbd.size = bufBytes;
        int eMap = hip.hipExternalMemoryGetMappedBuffer(&outPtr, outExt, &mbd);
        if (eMap != 0 || !outPtr) {
            char b[128]; std::snprintf(b, sizeof(b), "hipExternalMemoryGetMappedBuffer(sz=%llu) err=%d", (unsigned long long)bufBytes, eMap);
            outErr = b;
            return false;
        }
        return true;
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

RifeHipRdna4::RifeHipRdna4() : m(new Impl()) {}
RifeHipRdna4::~RifeHipRdna4() { Shutdown(); delete m; m = nullptr; }

ID3D11UnorderedAccessView* RifeHipRdna4::Img0Uav() const { return m->d11Img0Uav.Get(); }
ID3D11UnorderedAccessView* RifeHipRdna4::Img1Uav() const { return m->d11Img1Uav.Get(); }
ID3D11ShaderResourceView* RifeHipRdna4::FlowSrv() const { return m->d11FlowSrv.Get(); }
ID3D11ShaderResourceView* RifeHipRdna4::MaskSrv() const { return m->d11MaskSrv.Get(); }

void RifeHipRdna4::Shutdown() {
    if (!m) return;
    if (m->stream && m->hip.hipStreamSynchronize) m->hip.hipStreamSynchronize(m->stream);
    if (m->d12Queue && m->d12Fence) m->waitD12Cpu();

    if (m->graphExec && m->hip.hipGraphExecDestroy) { m->hip.hipGraphExecDestroy(m->graphExec); m->graphExec = nullptr; }
    if (m->graph && m->hip.hipGraphDestroy) { m->hip.hipGraphDestroy(m->graph); m->graph = nullptr; }
    if (m->evStart && m->hip.hipEventDestroy) { m->hip.hipEventDestroy(m->evStart); m->evStart = nullptr; }
    if (m->evEnd && m->hip.hipEventDestroy) { m->hip.hipEventDestroy(m->evEnd); m->evEnd = nullptr; }
    m->evPending = false;

    for (void* p : m->allocs) {
        if (p && m->hip.hipFree) m->hip.hipFree(p);
    }
    m->allocs.clear();

    if (m->extSem && m->hip.hipDestroyExternalSemaphore) { m->hip.hipDestroyExternalSemaphore(m->extSem); m->extSem = nullptr; }
    auto freeExt = [&](hipExternalMemory_t& em, void*& ptr) {
        if (ptr && m->hip.hipFree) { m->hip.hipFree(ptr); ptr = nullptr; }
        if (em && m->hip.hipDestroyExternalMemory) { m->hip.hipDestroyExternalMemory(em); em = nullptr; }
    };
    freeExt(m->extMask, m->dMask);
    freeExt(m->extFlow, m->dFlow);
    freeExt(m->extImg1, m->dImg1);
    freeExt(m->extImg0, m->dImg0);

    if (m->mod && m->hip.hipModuleUnload) { m->hip.hipModuleUnload(m->mod); m->mod = nullptr; }
    if (m->stream && m->hip.hipStreamDestroy) { m->hip.hipStreamDestroy(m->stream); m->stream = nullptr; }

    m->d12BufMask.Reset(); m->d12BufFlow.Reset(); m->d12BufImg1.Reset(); m->d12BufImg0.Reset();
    m->d11MaskSrv.Reset(); m->d11FlowSrv.Reset(); m->d11Img1Uav.Reset(); m->d11Img0Uav.Reset();
    m->d11Mask.Reset(); m->d11Flow.Reset(); m->d11Img1.Reset(); m->d11Img0.Reset();
    m->d12Mask.Reset(); m->d12Flow.Reset(); m->d12Img1.Reset(); m->d12Img0.Reset();
    m->d12CopyOutList.Reset(); m->d12CopyOutAlloc.Reset();
    m->d12CopyInList.Reset(); m->d12CopyInAlloc.Reset();
    m->d12Fence.Reset(); m->d12Queue.Reset(); m->d12Dev.Reset();
    m->d11Fence.Reset(); m->d11Ctx4.Reset(); m->d11Dev5.Reset();
    m_ready = false;
}

bool RifeHipRdna4::Init(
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
        outError = "Invalid arguments to RifeHipRdna4::Init";
        return false;
    }

    // 1. Verify DXGI adapter is AMD (VendorId 0x1002).
    ComPtr<IDXGIDevice> dxgiDev;
    ComPtr<IDXGIAdapter> adapter;
    if (FAILED(d3d11Device->QueryInterface(IID_PPV_ARGS(&dxgiDev)))
        || FAILED(dxgiDev->GetAdapter(&adapter))) {
        outError = "Failed getting DXGI adapter";
        return false;
    }
    DXGI_ADAPTER_DESC adapterDesc{};
    adapter->GetDesc(&adapterDesc);
    if (adapterDesc.VendorId != 0x1002u) {
        outError = "Non-AMD adapter; skipping RDNA 4 HIP path";
        return false;
    }

    // 2. Load amdhip64_7.dll from System32 (ships with stock AMD Adrenalin drivers).
    if (!m->hipDll) {
        m->hipDll = LoadLibraryExW(L"amdhip64_7.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    std::string missingFn;
    if (!m->hipDll || !m->hip.load(m->hipDll, missingFn)) {
        outError = !m->hipDll ? "amdhip64_7.dll unavailable" : ("amdhip64_7.dll missing symbol: " + missingFn);
        return false;
    }
    if (m->hip.hipInit(0) != 0) {
        outError = "hipInit failed";
        return false;
    }
    int devCount = 0;
    if (m->hip.hipGetDeviceCount(&devCount) != 0 || devCount <= 0) {
        outError = "No HIP devices found";
        return false;
    }

    // Find matching RDNA 4 HIP device (gfx1201 or gfx1200).
    char adapterNameUtf8[128]{};
    WideCharToMultiByte(CP_UTF8, 0, adapterDesc.Description, -1, adapterNameUtf8, sizeof(adapterNameUtf8), nullptr, nullptr);
    const char* archTag = nullptr;
    int chosenDev = -1;
    for (int d = 0; d < devCount; ++d) {
        if (m->hip.hipSetDevice(d) != 0) continue;
        hipModule_t testMod = nullptr;
        if (m->hip.hipModuleLoadData(&testMod, kRifeHsaco_gfx1201) == 0) {
            m->mod = testMod;
            archTag = "gfx1201";
            chosenDev = d;
            break;
        }
        if (m->hip.hipModuleLoadData(&testMod, kRifeHsaco_gfx1200) == 0) {
            m->mod = testMod;
            archTag = "gfx1200";
            chosenDev = d;
            break;
        }
    }
    if (chosenDev < 0 || !m->mod) {
        outError = "GPU is not RDNA 4 (gfx1200/gfx1201)";
        return false;
    }

    if (m->hip.hipModuleGetFunction(&m->fnHeadCnn0, m->mod, "head_cnn0_b4_f16") != 0
        || m->hip.hipModuleGetFunction(&m->fnHeadUnpack, m->mod, "head_unpack_b4_f16") != 0
        || m->hip.hipModuleGetFunction(&m->fnConvF16M16, m->mod, "conv3x3_f16_m16") != 0
        || m->hip.hipModuleGetFunction(&m->fnConvF16M64, m->mod, "conv3x3_f16_m64") != 0
        || m->hip.hipModuleGetFunction(&m->fnConvLast4Tap, m->mod, "conv_last_4tap_f16") != 0
        || m->hip.hipModuleGetFunction(&m->fnConvFp8Small, m->mod, "conv3x3_fp8_small") != 0
        || m->hip.hipModuleGetFunction(&m->fnConvFp8M32, m->mod, "conv3x3_fp8_m32") != 0
        || m->hip.hipModuleGetFunction(&m->fnConvFp8M64, m->mod, "conv3x3_fp8_m64") != 0
        || m->hip.hipModuleGetFunction(&m->fnBlockPack, m->mod, "block_pack_f16") != 0
        || m->hip.hipModuleGetFunction(&m->fnUpAcc, m->mod, "up_acc_f16") != 0) {
        outError = "Failed resolving RDNA 4 HSACO kernel entry points";
        return false;
    }

    // Optional env override to benchmark pure FP16 WMMA vs FP8 WMMA on convblocks.
    char fp16Env[8]{};
    m->useFp8Convblock = !(GetEnvironmentVariableA("ALVR_RIFE_HIP_FP16", fp16Env, sizeof(fp16Env)) > 0 && fp16Env[0] == '1');

    // 3. Load AFXRIFE2 weights.
    ParsedModelWeights parsed;
    if (!loadAfxwV2Weights(weightsPath, parsed, outError)) return false;
    m->modelHdr = parsed.hdr;
    const uint32_t numBlocks = parsed.hdr.blocks;
    const int align = static_cast<int>(parsed.hdr.alignPx);
    // All convblock channels must be multiples of 32 for FP8 BK=32 kernel (true for RIFE 4.26/4.25/4.22-lite).
    for (uint32_t b = 0; b < numBlocks; ++b) {
        if ((parsed.hdr.c[b] % 32u) != 0u) {
            m->useFp8Convblock = false;
            if ((parsed.hdr.c[b] % 16u) != 0u) {
                outError = "Model channel count not multiple of 16; falling back to DirectML";
                return false;
            }
        }
    }

    neuralScale = std::clamp(neuralScale, 0.2f, 1.0f);
    m_netW = std::max(align, static_cast<int>(std::lround(eyeWidth * neuralScale)));
    m_netH = std::max(align, static_cast<int>(std::lround(eyeHeight * neuralScale)));
    m_padW = ((m_netW + align - 1) / align) * align;
    m_padH = ((m_netH + align - 1) / align) * align;

    // 4. Create lightweight D3D12 bridge device + shared textures/buffers/fence.
    if (FAILED(d3d11Device->QueryInterface(IID_PPV_ARGS(&m->d11Dev5)))
        || FAILED(d3d11Context->QueryInterface(IID_PPV_ARGS(&m->d11Ctx4)))) {
        outError = "Failed querying ID3D11Device5/Context4";
        return false;
    }
    if (!m->d3d12Dll) {
        m->d3d12Dll = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    auto pD3D12CreateDevice = m->d3d12Dll
        ? reinterpret_cast<PfnD3D12CreateDevice>(GetProcAddress(m->d3d12Dll, "D3D12CreateDevice"))
        : nullptr;
    if (!pD3D12CreateDevice
        || FAILED(pD3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&m->d12Dev)))) {
        outError = "D3D12CreateDevice failed";
        return false;
    }
    D3D12_COMMAND_QUEUE_DESC qDesc{};
    qDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qDesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
    if (FAILED(m->d12Dev->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&m->d12Queue)))) {
        qDesc.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        if (FAILED(m->d12Dev->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&m->d12Queue)))) {
            outError = "CreateCommandQueue failed";
            return false;
        }
    }

    if (FAILED(m->d12Dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&m->d12Fence)))) {
        outError = "CreateFence(SHARED) failed";
        return false;
    }
    UniqueHandle hFence;
    if (FAILED(m->d12Dev->CreateSharedHandle(m->d12Fence.Get(), nullptr, GENERIC_ALL, nullptr, &hFence.value))
        || FAILED(m->d11Dev5->OpenSharedFence(hFence.value, IID_PPV_ARGS(&m->d11Fence)))) {
        outError = "Shared fence open failed";
        return false;
    }
    m->cpuFenceEvent.value = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    hipExternalSemaphoreHandleDesc esd{};
    esd.type = 4; // hipExternalSemaphoreHandleTypeD3D12Fence
    esd.handle.win32.handle = hFence.value;
    if (m->hip.hipImportExternalSemaphore(&m->extSem, &esd) != 0) {
        outError = "hipImportExternalSemaphore(D3D12Fence) failed";
        return false;
    }

    const UINT sbsW = static_cast<UINT>(m_padW * 2);
    const UINT sbsH = static_cast<UINT>(m_padH);
    m->rowPitchBytes = static_cast<uint32_t>(alignUp(static_cast<uint64_t>(sbsW) * 8u, 256u));
    m->rowPitchHalfs = m->rowPitchBytes / 2u;
    m->linearBufBytes = static_cast<uint64_t>(m->rowPitchBytes) * sbsH;

    if (FAILED(m->createSharedTex2D(sbsW, sbsH, m->d12Img0, m->d11Img0))
        || FAILED(m->createSharedTex2D(sbsW, sbsH, m->d12Img1, m->d11Img1))
        || FAILED(m->createSharedTex2D(sbsW, sbsH, m->d12Flow, m->d11Flow))
        || FAILED(m->createSharedTex2D(sbsW, sbsH, m->d12Mask, m->d11Mask))) {
        outError = "Failed creating shared D3D12<->D3D11 textures";
        return false;
    }
    if (FAILED(d3d11Device->CreateUnorderedAccessView(m->d11Img0.Get(), nullptr, &m->d11Img0Uav))
        || FAILED(d3d11Device->CreateUnorderedAccessView(m->d11Img1.Get(), nullptr, &m->d11Img1Uav))
        || FAILED(d3d11Device->CreateShaderResourceView(m->d11Flow.Get(), nullptr, &m->d11FlowSrv))
        || FAILED(d3d11Device->CreateShaderResourceView(m->d11Mask.Get(), nullptr, &m->d11MaskSrv))) {
        outError = "Failed creating D3D11 shared texture views";
        return false;
    }
    if (!m->createSharedLinearBuf(m->linearBufBytes, m->d12BufImg0, m->extImg0, m->dImg0, outError)
        || !m->createSharedLinearBuf(m->linearBufBytes, m->d12BufImg1, m->extImg1, m->dImg1, outError)
        || !m->createSharedLinearBuf(m->linearBufBytes, m->d12BufFlow, m->extFlow, m->dFlow, outError)
        || !m->createSharedLinearBuf(m->linearBufBytes, m->d12BufMask, m->extMask, m->dMask, outError)) {
        return false;
    }

    // Pre-record reusable D3D12 copy-in and copy-out command lists once.
    auto recordCopyList = [&](
        bool copyIn,
        ComPtr<ID3D12CommandAllocator>& alloc,
        ComPtr<ID3D12GraphicsCommandList>& list
    ) -> bool {
        if (FAILED(m->d12Dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)))
            || FAILED(m->d12Dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list)))) {
            return false;
        }
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        fp.Offset = 0;
        fp.Footprint.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        fp.Footprint.Width = sbsW;
        fp.Footprint.Height = sbsH;
        fp.Footprint.Depth = 1;
        fp.Footprint.RowPitch = m->rowPitchBytes;

        auto doCopy = [&](ID3D12Resource* tex, ID3D12Resource* buf) {
            D3D12_TEXTURE_COPY_LOCATION texLoc{};
            texLoc.pResource = tex;
            texLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            texLoc.SubresourceIndex = 0;
            D3D12_TEXTURE_COPY_LOCATION bufLoc{};
            bufLoc.pResource = buf;
            bufLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            bufLoc.PlacedFootprint = fp;
            if (copyIn) list->CopyTextureRegion(&bufLoc, 0, 0, 0, &texLoc, nullptr);
            else list->CopyTextureRegion(&texLoc, 0, 0, 0, &bufLoc, nullptr);
        };

        D3D12_RESOURCE_BARRIER b[4]{};
        auto setB = [&](int i, ID3D12Resource* r, D3D12_RESOURCE_STATES s0, D3D12_RESOURCE_STATES s1) {
            b[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b[i].Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, s0, s1 };
        };
        if (copyIn) {
            setB(0, m->d12Img0.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            setB(1, m->d12Img1.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            setB(2, m->d12BufImg0.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            setB(3, m->d12BufImg1.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            list->ResourceBarrier(4, b);
            doCopy(m->d12Img0.Get(), m->d12BufImg0.Get());
            doCopy(m->d12Img1.Get(), m->d12BufImg1.Get());
            setB(0, m->d12Img0.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            setB(1, m->d12Img1.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            setB(2, m->d12BufImg0.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            setB(3, m->d12BufImg1.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            list->ResourceBarrier(4, b);
        } else {
            setB(0, m->d12Flow.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            setB(1, m->d12Mask.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            setB(2, m->d12BufFlow.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            setB(3, m->d12BufMask.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            list->ResourceBarrier(4, b);
            doCopy(m->d12Flow.Get(), m->d12BufFlow.Get());
            doCopy(m->d12Mask.Get(), m->d12BufMask.Get());
            setB(0, m->d12Flow.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            setB(1, m->d12Mask.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            setB(2, m->d12BufFlow.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            setB(3, m->d12BufMask.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            list->ResourceBarrier(4, b);
        }
        return SUCCEEDED(list->Close());
    };
    if (!recordCopyList(true, m->d12CopyInAlloc, m->d12CopyInList)
        || !recordCopyList(false, m->d12CopyOutAlloc, m->d12CopyOutList)) {
        outError = "Failed recording D3D12 bridge copy command lists";
        return false;
    }

    // 5. Create HIP stream, events, working buffers, and upload reordered FP16 / FP8 weights.
    if (m->hip.hipStreamCreateWithFlags(&m->stream, 1) != 0
        || m->hip.hipEventCreate(&m->evStart) != 0
        || m->hip.hipEventCreate(&m->evEnd) != 0) {
        outError = "Failed creating HIP stream/events";
        return false;
    }

    const size_t padH = static_cast<size_t>(m_padH);
    const size_t padW = static_cast<size_t>(m_padW);
    m->d_tVal = m->hipAlloc(16);
    m->d_f0 = m->hipAlloc(2 * padH * padW * 4 * 2);
    m->d_f1 = m->hipAlloc(2 * padH * padW * 4 * 2);

    size_t maxBlockInBytes = 0;
    size_t maxActBytes = 4 * (padH / 2) * (padW / 2) * 16 * 2; // Head batch=4 intermediate
    for (uint32_t b = 0; b < numBlocks; ++b) {
        const size_t s = parsed.hdr.scale[b];
        const size_t hb = padH / s;
        const size_t wb = padW / s;
        const size_t c = parsed.hdr.c[b];
        maxBlockInBytes = std::max(maxBlockInBytes, 2 * hb * wb * parsed.hdr.inPad[b] * 2);
        maxActBytes = std::max(maxActBytes, 2 * (hb / 2) * (wb / 2) * (c / 2) * 2);
        maxActBytes = std::max(maxActBytes, 2 * (hb / 4) * (wb / 4) * c * 2);
        m->d_pyr[b] = m->hipAlloc(2 * (hb / 4) * (wb / 4) * parsed.hdr.lastOut[b] * 2);
        if (!m->d_pyr[b]) { outError = "hipMalloc pyr failed"; return false; }
    }
    m->d_blockIn = m->hipAlloc(maxBlockInBytes);
    m->d_actA = m->hipAlloc(maxActBytes);
    m->d_actB = m->hipAlloc(maxActBytes);
    if (!m->d_tVal || !m->d_f0 || !m->d_f1 || !m->d_blockIn || !m->d_actA || !m->d_actB) {
        outError = "hipMalloc working buffers failed";
        return false;
    }

    auto uploadRaw = [&](const void* src, size_t bytes) -> void* {
        void* p = m->hipAlloc(bytes);
        if (!p) return nullptr;
        if (m->hip.hipMemcpyHtoD(p, src, bytes) != 0) return nullptr;
        return p;
    };

    // Reorder FP16 weights from KRSC [K][3][3][C] -> [9][C/16][K][16]
    auto uploadWeightF16 = [&](const ParsedConvLayer& l) -> void* {
        const int K = l.outC;
        const int C = l.inC;
        const int kgCount = C / 16;
        std::vector<uint16_t> dst(static_cast<size_t>(9) * kgCount * K * 16, 0);
        for (int tap = 0; tap < 9; ++tap) {
            for (int kg = 0; kg < kgCount; ++kg) {
                for (int oc = 0; oc < K; ++oc) {
                    const uint16_t* src = l.weightFp16.data() + (static_cast<size_t>(oc) * 9 + tap) * C + kg * 16;
                    uint16_t* out = dst.data() + ((static_cast<size_t>(tap) * kgCount + kg) * K + oc) * 16;
                    std::memcpy(out, src, 16 * 2);
                }
            }
        }
        return uploadRaw(dst.data(), dst.size() * 2);
    };

    // Quantize & reorder FP8 weights from KRSC FP16 [K][3][3][C] -> [9][C/32][K][32] FP8 + wScale[K] + biasF32[K]
    struct Fp8LayerGpu {
        void* w = nullptr;
        void* scale = nullptr;
        void* bias = nullptr;
    };
    auto uploadWeightFp8 = [&](const ParsedConvLayer& l, Fp8LayerGpu& out) -> bool {
        const int K = l.outC;
        const int C = l.inC;
        const int kgCount = C / 32;
        std::vector<float> wScale(static_cast<size_t>(K), 1.0f);
        std::vector<float> biasF32(static_cast<size_t>(K), 0.0f);
        std::vector<uint8_t> dst(static_cast<size_t>(9) * kgCount * K * 32, 0);

        for (int oc = 0; oc < K; ++oc) {
            biasF32[static_cast<size_t>(oc)] = halfToFloat(l.biasFp16[static_cast<size_t>(oc)]);
            float maxAbs = 0.0f;
            const uint16_t* row = l.weightFp16.data() + static_cast<size_t>(oc) * 9 * C;
            for (int i = 0; i < 9 * C; ++i) {
                maxAbs = std::max(maxAbs, std::fabs(halfToFloat(row[i])));
            }
            const float sc = (maxAbs > 1e-6f) ? (maxAbs / 240.0f) : 1.0f;
            const float invSc = 1.0f / sc;
            wScale[static_cast<size_t>(oc)] = sc * kActScale;

            for (int tap = 0; tap < 9; ++tap) {
                for (int kg = 0; kg < kgCount; ++kg) {
                    uint8_t* outPtr = dst.data() + ((static_cast<size_t>(tap) * kgCount + kg) * K + oc) * 32;
                    const uint16_t* srcPtr = row + tap * C + kg * 32;
                    for (int j = 0; j < 32; ++j) {
                        outPtr[j] = floatToE4M3(halfToFloat(srcPtr[j]) * invSc);
                    }
                }
            }
        }
        out.w = uploadRaw(dst.data(), dst.size());
        out.scale = uploadRaw(wScale.data(), wScale.size() * 4);
        out.bias = uploadRaw(biasF32.data(), biasF32.size() * 4);
        return out.w && out.scale && out.bias;
    };

    // Pack 4-tap parity-grouped lastconv weights: [4 parities][4 taps][C/16][parityPadM][16] + bias [4][parityPadM]
    auto uploadLast4Tap = [&](const ParsedConvLayer& l, int numCh, int parityPadM, void*& outW, void*& outB) -> bool {
        const int C = l.inC;
        const int kgCount = C / 16;
        std::vector<uint16_t> dstW(static_cast<size_t>(4) * 4 * kgCount * parityPadM * 16, 0);
        std::vector<uint16_t> dstB(static_cast<size_t>(4) * parityPadM, 0);
        for (int parity = 0; parity < 4; ++parity) {
            const int py = parity >> 1;
            const int px = parity & 1;
            for (int sub = 0; sub < 4; ++sub) {
                const int sy = sub >> 1;
                const int sx = sub & 1;
                const int uy = (py << 1) | sy;
                const int ux = (px << 1) | sx;
                for (int co = 0; co < numCh; ++co) {
                    const int srcO = (uy * 4 + ux) * numCh + co;
                    const int dstOc = sub * numCh + co;
                    dstB[static_cast<size_t>(parity) * parityPadM + dstOc] = l.biasFp16[static_cast<size_t>(srcO)];
                    for (int t4 = 0; t4 < 4; ++t4) {
                        const int dr = py + (t4 >> 1);
                        const int dc = px + (t4 & 1);
                        const int srcTap = dr * 3 + dc;
                        for (int kg = 0; kg < kgCount; ++kg) {
                            const uint16_t* src = l.weightFp16.data()
                                + (static_cast<size_t>(srcO) * 9 + srcTap) * C + kg * 16;
                            uint16_t* out = dstW.data()
                                + (((static_cast<size_t>(parity) * 4 + t4) * kgCount + kg) * parityPadM + dstOc) * 16;
                            std::memcpy(out, src, 16 * 2);
                        }
                    }
                }
            }
        }
        outW = uploadRaw(dstW.data(), dstW.size() * 2);
        outB = uploadRaw(dstB.data(), dstB.size() * 2);
        return outW && outB;
    };

    // Upload Head weights
    void* dHeadW[4]{};
    void* dHeadB[4]{};
    dHeadW[0] = uploadRaw(parsed.head[0].weightFp16.data(), parsed.head[0].weightFp16.size() * 2);
    dHeadB[0] = uploadRaw(parsed.head[0].biasFp16.data(), parsed.head[0].biasFp16.size() * 2);
    for (int i = 1; i < 4; ++i) {
        dHeadW[i] = uploadWeightF16(parsed.head[i]);
        dHeadB[i] = uploadRaw(parsed.head[i].biasFp16.data(), parsed.head[i].biasFp16.size() * 2);
        if (!dHeadW[i] || !dHeadB[i]) { outError = "Failed uploading Head weights"; return false; }
    }

    // Upload IFBlock weights
    struct BlockGpu {
        void* wF16[11]{};
        void* bF16[11]{};
        Fp8LayerGpu fp8[kConvBlock]{};
    };
    std::vector<BlockGpu> blkGpu(numBlocks);
    for (uint32_t b = 0; b < numBlocks; ++b) {
        for (int li : { 0, 1 }) {
            blkGpu[b].wF16[li] = uploadWeightF16(parsed.blocks[b][li]);
            blkGpu[b].bF16[li] = uploadRaw(parsed.blocks[b][li].biasFp16.data(), parsed.blocks[b][li].biasFp16.size() * 2);
            if (!blkGpu[b].wF16[li] || !blkGpu[b].bF16[li]) { outError = "Failed uploading IFBlock F16 weights"; return false; }
        }
        const int numCh = static_cast<int>(parsed.hdr.lastOut[b] / 16u);
        const int parityPadM = (numCh == 5) ? 32 : 64;
        if (!uploadLast4Tap(parsed.blocks[b][10], numCh, parityPadM, blkGpu[b].wF16[10], blkGpu[b].bF16[10])) {
            outError = "Failed uploading 4-tap lastconv weights";
            return false;
        }
        for (int k = 0; k < kConvBlock; ++k) {
            if (m->useFp8Convblock) {
                if (!uploadWeightFp8(parsed.blocks[b][2 + k], blkGpu[b].fp8[k])) {
                    outError = "Failed uploading IFBlock FP8 weights";
                    return false;
                }
            } else {
                blkGpu[b].wF16[2 + k] = uploadWeightF16(parsed.blocks[b][2 + k]);
                blkGpu[b].bF16[2 + k] = uploadRaw(parsed.blocks[b][2 + k].biasFp16.data(), parsed.blocks[b][2 + k].biasFp16.size() * 2);
                if (!blkGpu[b].wF16[2 + k] || !blkGpu[b].bF16[2 + k]) { outError = "Failed uploading IFBlock F16 convblock"; return false; }
            }
        }
    }

    // 6. Capture the entire RIFE 4.26 stereo inference pipeline into ONE HIP Graph!
    if (m->hip.hipStreamBeginCapture(m->stream, 0) != 0) {
        outError = "hipStreamBeginCapture failed";
        return false;
    }

    auto launchConvF16 = [&](
        void* inPtr, void* wPtr, void* bPtr, void* outPtr,
        int batchN, int Hi, int Wi, int Ci, int Ho, int Wo, int Co, int stride, int flags
    ) -> bool {
        float invSc = kInvActScale;
        const int totalPix = batchN * Ho * Wo;
        if (Co == 16) {
            void* args[] = { &inPtr, &wPtr, &bPtr, &outPtr, &batchN, &Hi, &Wi, &Ci, &Ho, &Wo, &Co, &stride, &flags, &invSc };
            return m->hip.hipModuleLaunchKernel(
                m->fnConvF16M16,
                static_cast<unsigned>((totalPix + 255) / 256), 1u, 1u,
                128u, 1u, 1u, 0u, m->stream, args, nullptr
            ) == 0;
        }
        void* args[] = { &inPtr, &wPtr, &bPtr, &outPtr, &Hi, &Wi, &Ci, &Ho, &Wo, &Co, &stride, &flags, &invSc };
        return m->hip.hipModuleLaunchKernel(
            m->fnConvF16M64,
            static_cast<unsigned>((totalPix + 127) / 128), static_cast<unsigned>((Co + 63) / 64), 1u,
            128u, 1u, 1u, 0u, m->stream, args, nullptr
        ) == 0;
    };

    auto launchLast4Tap = [&](
        void* inPtr, void* wPtr, void* bPtr, void* outPtr,
        int H, int W, int Ci, int numCh, int parityPadM
    ) -> bool {
        void* args[] = { &inPtr, &wPtr, &bPtr, &outPtr, &H, &W, &Ci, &numCh, &parityPadM };
        const int totalPix = 2 * H * W;
        return m->hip.hipModuleLaunchKernel(
            m->fnConvLast4Tap,
            static_cast<unsigned>((totalPix + 127) / 128), 1u, 4u,
            128u, 1u, 1u, 0u, m->stream, args, nullptr
        ) == 0;
    };

    auto launchConvFp8 = [&](
        void* inPtr, const Fp8LayerGpu& layer, void* outPtr, int H, int W, int C, int flags
    ) -> bool {
        void* wPtr = layer.w;
        void* sPtr = layer.scale;
        void* bPtr = layer.bias;
        float invSc = kInvActScale;
        void* args[] = { &inPtr, &wPtr, &sPtr, &bPtr, &outPtr, &H, &W, &C, &flags, &invSc };
        const int totalPix = 2 * H * W;
        if (totalPix <= 2048) {
            return m->hip.hipModuleLaunchKernel(
                m->fnConvFp8Small,
                static_cast<unsigned>((totalPix + 31) / 32), static_cast<unsigned>((C + 31) / 32), 1u,
                128u, 1u, 1u, 0u, m->stream, args, nullptr
            ) == 0;
        }
        if (C == 32) {
            return m->hip.hipModuleLaunchKernel(
                m->fnConvFp8M32,
                static_cast<unsigned>((totalPix + 127) / 128), 1u, 1u,
                128u, 1u, 1u, 0u, m->stream, args, nullptr
            ) == 0;
        }
        return m->hip.hipModuleLaunchKernel(
            m->fnConvFp8M64,
            static_cast<unsigned>((totalPix + 127) / 128), static_cast<unsigned>((C + 63) / 64), 1u,
            128u, 1u, 1u, 0u, m->stream, args, nullptr
        ) == 0;
    };

    bool capOk = true;
    const int W = m_padW;
    const int H = m_padH;
    const int rpHalfs = static_cast<int>(m->rowPitchHalfs);

    // A. Head encoder on img0 + img1 together (batch=4 -> d_f0 & d_f1 in ONE pass!)
    {
        int wVal = W, hVal = H, rpVal = rpHalfs;
        void* a0[] = { &m->dImg0, &m->dImg1, &dHeadW[0], &dHeadB[0], &m->d_actA, &wVal, &hVal, &rpVal };
        capOk = capOk && (m->hip.hipModuleLaunchKernel(
            m->fnHeadCnn0,
            static_cast<unsigned>((W / 2 + 15) / 16), static_cast<unsigned>((H / 2 + 7) / 8), 4u,
            16u, 8u, 1u, 0u, m->stream, a0, nullptr
        ) == 0);
        capOk = capOk && launchConvF16(m->d_actA, dHeadW[1], dHeadB[1], m->d_actB, 4, H / 2, W / 2, 16, H / 2, W / 2, 16, 1, 1);
        capOk = capOk && launchConvF16(m->d_actB, dHeadW[2], dHeadB[2], m->d_actA, 4, H / 2, W / 2, 16, H / 2, W / 2, 16, 1, 1);
        capOk = capOk && launchConvF16(m->d_actA, dHeadW[3], dHeadB[3], m->d_actB, 4, H / 2, W / 2, 16, H / 2, W / 2, 16, 1, 0);
        void* a4[] = { &m->d_actB, &m->d_f0, &m->d_f1, &wVal, &hVal };
        capOk = capOk && (m->hip.hipModuleLaunchKernel(
            m->fnHeadUnpack,
            static_cast<unsigned>((W / 2 + 15) / 16), static_cast<unsigned>((H / 2 + 7) / 8), 4u,
            16u, 8u, 1u, 0u, m->stream, a4, nullptr
        ) == 0);
    }

    // B. Coarse-to-fine IFBlock pyramid (batch=2 everywhere!)
    int sc0 = static_cast<int>(parsed.hdr.scale[0]);
    int sc1 = static_cast<int>(parsed.hdr.scale[1]);
    int sc2 = static_cast<int>(parsed.hdr.scale[2]);
    int sc3 = static_cast<int>(parsed.hdr.scale[3]);
    int sc4 = static_cast<int>(parsed.hdr.scale[4]);
    void* p0 = m->d_pyr[0];
    void* p1 = (numBlocks > 1) ? m->d_pyr[1] : p0;
    void* p2 = (numBlocks > 2) ? m->d_pyr[2] : p0;
    void* p3 = (numBlocks > 3) ? m->d_pyr[3] : p0;
    void* p4 = (numBlocks > 4) ? m->d_pyr[4] : p0;

    for (uint32_t b = 0; b < numBlocks && capOk; ++b) {
        const int s = static_cast<int>(parsed.hdr.scale[b]);
        const int wb = W / s;
        const int hb = H / s;
        const int inPad = static_cast<int>(parsed.hdr.inPad[b]);
        const int c = static_cast<int>(parsed.hdr.c[b]);
        const int lastOut = static_cast<int>(parsed.hdr.lastOut[b]);

        {
            int wVal = W, hVal = H, rpVal = rpHalfs, bIdx = static_cast<int>(b), sVal = s;
            void* args[] = {
                &m->dImg0, &m->dImg1, &m->d_f0, &m->d_f1,
                &p0, &p1, &p2, &p3, &m->d_tVal, &m->d_blockIn,
                &wVal, &hVal, &rpVal, &bIdx, &sVal, &sc0, &sc1, &sc2, &sc3
            };
            capOk = capOk && (m->hip.hipModuleLaunchKernel(
                m->fnBlockPack,
                static_cast<unsigned>((wb + 15) / 16), static_cast<unsigned>((hb + 7) / 8), 2u,
                16u, 8u, 1u, 0u, m->stream, args, nullptr
            ) == 0);
        }

        // conv0a: inPad -> c/2 (FP16 -> FP16, LeakyReLU)
        capOk = capOk && launchConvF16(
            m->d_blockIn, blkGpu[b].wF16[0], blkGpu[b].bF16[0], m->d_actA,
            2, hb, wb, inPad, hb / 2, wb / 2, c / 2, 2, 1
        );
        // conv0b: c/2 -> c (FP16 -> FP8 if useFp8Convblock else FP16, LeakyReLU)
        const int conv0bFlags = m->useFp8Convblock ? 3 : 1;
        capOk = capOk && launchConvF16(
            m->d_actA, blkGpu[b].wF16[1], blkGpu[b].bF16[1], m->d_actB,
            2, hb / 2, wb / 2, c / 2, hb / 4, wb / 4, c, 2, conv0bFlags
        );

        // 8x ResConv (identity folded!)
        void* curIn = m->d_actB;
        void* curOut = m->d_actA;
        for (int k = 0; k < kConvBlock && capOk; ++k) {
            if (m->useFp8Convblock) {
                const int fl = (k < kConvBlock - 1) ? 3 : 1;
                capOk = capOk && launchConvFp8(curIn, blkGpu[b].fp8[k], curOut, hb / 4, wb / 4, c, fl);
            } else {
                capOk = capOk && launchConvF16(
                    curIn, blkGpu[b].wF16[2 + k], blkGpu[b].bF16[2 + k], curOut,
                    2, hb / 4, wb / 4, c, hb / 4, wb / 4, c, 1, 1
                );
            }
            std::swap(curIn, curOut);
        }

        // Sparse 4-tap lastconv (ConvTranspose2d + PixelShuffle(2)) -> d_pyr[b]
        const int numCh = lastOut / 16;
        const int parityPadM = (numCh == 5) ? 32 : 64;
        capOk = capOk && launchLast4Tap(
            curIn, blkGpu[b].wF16[10], blkGpu[b].bF16[10], m->d_pyr[b],
            hb / 4, wb / 4, c, numCh, parityPadM
        );
    }

    // C. Final UpAcc -> dFlow & dMask (both eyes in one dispatch!)
    if (capOk) {
        int wVal = W, hVal = H, rpVal = rpHalfs;
        int nbVal = static_cast<int>(numBlocks);
        int lastCh = static_cast<int>(parsed.hdr.lastOut[numBlocks - 1] / 16u);
        void* args[] = {
            &p0, &p1, &p2, &p3, &p4, &m->dFlow, &m->dMask,
            &wVal, &hVal, &rpVal, &nbVal, &sc0, &sc1, &sc2, &sc3, &sc4, &lastCh
        };
        capOk = (m->hip.hipModuleLaunchKernel(
            m->fnUpAcc,
            static_cast<unsigned>((W + 15) / 16), static_cast<unsigned>((H + 7) / 8), 2u,
            16u, 8u, 1u, 0u, m->stream, args, nullptr
        ) == 0);
    }

    if (m->hip.hipStreamEndCapture(m->stream, &m->graph) != 0 || !capOk || !m->graph) {
        outError = "hipStreamEndCapture failed";
        return false;
    }
    if (m->hip.hipGraphInstantiate(&m->graphExec, m->graph, nullptr, nullptr, 0) != 0 || !m->graphExec) {
        outError = "hipGraphInstantiate failed";
        return false;
    }

    // Optional one-shot stage profiler (ALVR_RIFE_PROFILE=1) outside graph capture.
    char profEnv[8]{};
    if (GetEnvironmentVariableA("ALVR_RIFE_PROFILE", profEnv, sizeof(profEnv)) > 0 && profEnv[0] == '1') {
        float halfT = 0.5f;
        m->hip.hipMemcpyHtoD(m->d_tVal, &halfT, 4);
        // Warmup graph twice first
        m->hip.hipGraphLaunch(m->graphExec, m->stream);
        m->hip.hipGraphLaunch(m->graphExec, m->stream);
        m->hip.hipStreamSynchronize(m->stream);

        hipEvent_t ev[32]{};
        for (int i = 0; i < 32; ++i) m->hip.hipEventCreate(&ev[i]);
        int ei = 0;
        auto mark = [&]() { m->hip.hipEventRecord(ev[ei++], m->stream); };
        mark(); // 0: start
        {
            int wVal = W, hVal = H, rpVal = rpHalfs;
            void* a0[] = { &m->dImg0, &m->dImg1, &dHeadW[0], &dHeadB[0], &m->d_actA, &wVal, &hVal, &rpVal };
            m->hip.hipModuleLaunchKernel(m->fnHeadCnn0, (W/2+15)/16, (H/2+7)/8, 4, 16, 8, 1, 0, m->stream, a0, nullptr);
            launchConvF16(m->d_actA, dHeadW[1], dHeadB[1], m->d_actB, 4, H/2, W/2, 16, H/2, W/2, 16, 1, 1);
            launchConvF16(m->d_actB, dHeadW[2], dHeadB[2], m->d_actA, 4, H/2, W/2, 16, H/2, W/2, 16, 1, 1);
            launchConvF16(m->d_actA, dHeadW[3], dHeadB[3], m->d_actB, 4, H/2, W/2, 16, H/2, W/2, 16, 1, 0);
            void* a4[] = { &m->d_actB, &m->d_f0, &m->d_f1, &wVal, &hVal };
            m->hip.hipModuleLaunchKernel(m->fnHeadUnpack, (W/2+15)/16, (H/2+7)/8, 4, 16, 8, 1, 0, m->stream, a4, nullptr);
        }
        mark(); // 1: after Head
        for (uint32_t b = 0; b < numBlocks; ++b) {
            const int s = static_cast<int>(parsed.hdr.scale[b]);
            const int wb = W / s, hb = H / s;
            const int inPad = static_cast<int>(parsed.hdr.inPad[b]);
            const int c = static_cast<int>(parsed.hdr.c[b]);
            const int lastOut = static_cast<int>(parsed.hdr.lastOut[b]);
            int wVal = W, hVal = H, rpVal = rpHalfs, bIdx = static_cast<int>(b), sVal = s;
            void* ap[] = { &m->dImg0, &m->dImg1, &m->d_f0, &m->d_f1, &p0, &p1, &p2, &p3, &m->d_tVal, &m->d_blockIn,
                           &wVal, &hVal, &rpVal, &bIdx, &sVal, &sc0, &sc1, &sc2, &sc3 };
            m->hip.hipModuleLaunchKernel(m->fnBlockPack, (wb+15)/16, (hb+7)/8, 2, 16, 8, 1, 0, m->stream, ap, nullptr);
            mark(); // pack
            launchConvF16(m->d_blockIn, blkGpu[b].wF16[0], blkGpu[b].bF16[0], m->d_actA, 2, hb, wb, inPad, hb/2, wb/2, c/2, 2, 1);
            launchConvF16(m->d_actA, blkGpu[b].wF16[1], blkGpu[b].bF16[1], m->d_actB, 2, hb/2, wb/2, c/2, hb/4, wb/4, c, 2, m->useFp8Convblock ? 3 : 1);
            mark(); // conv0
            void* curIn = m->d_actB; void* curOut = m->d_actA;
            for (int k = 0; k < kConvBlock; ++k) {
                if (m->useFp8Convblock) launchConvFp8(curIn, blkGpu[b].fp8[k], curOut, hb/4, wb/4, c, (k < kConvBlock-1) ? 3 : 1);
                else launchConvF16(curIn, blkGpu[b].wF16[2+k], blkGpu[b].bF16[2+k], curOut, 2, hb/4, wb/4, c, hb/4, wb/4, c, 1, 1);
                std::swap(curIn, curOut);
            }
            mark(); // convblock
            const int numCh = lastOut / 16;
            const int parityPadM = (numCh == 5) ? 32 : 64;
            launchLast4Tap(curIn, blkGpu[b].wF16[10], blkGpu[b].bF16[10], m->d_pyr[b], hb/4, wb/4, c, numCh, parityPadM);
            mark(); // lastconv
        }
        int wVal = W, hVal = H, rpVal = rpHalfs, nbVal = static_cast<int>(numBlocks), lastCh = static_cast<int>(parsed.hdr.lastOut[numBlocks-1]/16u);
        void* au[] = { &p0, &p1, &p2, &p3, &p4, &m->dFlow, &m->dMask, &wVal, &hVal, &rpVal, &nbVal, &sc0, &sc1, &sc2, &sc3, &sc4, &lastCh };
        m->hip.hipModuleLaunchKernel(m->fnUpAcc, (W+15)/16, (H+7)/8, 2, 16, 8, 1, 0, m->stream, au, nullptr);
        mark(); // upacc
        m->hip.hipStreamSynchronize(m->stream);

        auto dt = [&](int a, int b) { float ms = 0; m->hip.hipEventElapsedTime(&ms, ev[a], ev[b]); return ms; };
        std::printf("[HIP PROFILE %dx%d %s] Total=%.3f ms | Head=%.3f ms",
            W, H, m->useFp8Convblock ? "FP8" : "FP16", dt(0, ei - 1), dt(0, 1));
        for (uint32_t b = 0; b < numBlocks; ++b) {
            int base = 1 + 4 * b;
            std::printf(" | b%u(pk=%.3f c0=%.3f cb=%.3f lc=%.3f)",
                b, dt(base, base+1), dt(base+1, base+2), dt(base+2, base+3), dt(base+3, base+4));
        }
        std::printf(" | UpAcc=%.3f ms\n", dt(ei - 2, ei - 1));
        for (int i = 0; i < 32; ++i) m->hip.hipEventDestroy(ev[i]);
    }

    std::snprintf(
        m_stats.info,
        sizeof(m_stats.info),
        "%s RDNA 4 HIP %s WMMA (%s, %dx%d net / %dx%d pad) on %s",
        modelDisplayName(parsed.hdr.model),
        m->useFp8Convblock ? "FP8+FP16" : "FP16",
        archTag,
        m_netW,
        m_netH,
        m_padW,
        m_padH,
        adapterNameUtf8
    );
    m_ready = true;
    return true;
}

bool RifeHipRdna4::Run(float t, std::string& outError) {
    if (!m_ready) {
        outError = "RifeHipRdna4 not initialized";
        return false;
    }

    // Collect GPU timing from previous completed run if ready (skip first 2 cold-clock warmup runs).
    if (m->evPending && m->hip.hipEventQuery(m->evEnd) == 0) {
        float ms = 0.0f;
        if (m->hip.hipEventElapsedTime(&ms, m->evStart, m->evEnd) == 0 && ms > 0.0f) {
            m_stats.lastGpuMs = ms;
            if (m_stats.runs > 2) {
                m->gpuMsSum += ms;
                m->gpuMsSamples++;
                m_stats.avgGpuMs = static_cast<float>(m->gpuMsSum / static_cast<double>(m->gpuMsSamples));
            } else {
                m_stats.avgGpuMs = ms;
            }
        }
        m->evPending = false;
    }

    // 1. D3D11 signals -> D3D12 copies Img0/Img1 Tex2D -> linear buffers -> signals HIP
    const uint64_t v1 = ++m->fenceValue;
    HRESULT hr = m->d11Ctx4->Signal(m->d11Fence.Get(), v1);
    if (FAILED(hr)) {
        m_stats.failures++;
        outError = "D3D11 Signal fence failed";
        return false;
    }
    m->d11Ctx4->Flush();

    m->d12Queue->Wait(m->d12Fence.Get(), v1);
    ID3D12CommandList* inLists[] = { m->d12CopyInList.Get() };
    m->d12Queue->ExecuteCommandLists(1, inLists);
    const uint64_t v2 = ++m->fenceValue;
    m->d12Queue->Signal(m->d12Fence.Get(), v2);

    // 2. HIP waits on v2 -> updates 4-byte tVal -> replays entire RIFE 4.26 HIP Graph -> signals v3
    hipExternalSemaphoreWaitParams wp{};
    wp.params.fence.value = v2;
    if (m->hip.hipWaitExternalSemaphoresAsync(&m->extSem, &wp, 1, m->stream) != 0) {
        m_stats.failures++;
        outError = "hipWaitExternalSemaphoresAsync failed";
        return false;
    }
    if (!m->evPending) m->hip.hipEventRecord(m->evStart, m->stream);
    if (m->hip.hipMemcpyHtoDAsync(m->d_tVal, &t, sizeof(float), m->stream) != 0
        || m->hip.hipGraphLaunch(m->graphExec, m->stream) != 0) {
        m_stats.failures++;
        outError = "hipGraphLaunch failed";
        return false;
    }
    if (!m->evPending) {
        m->hip.hipEventRecord(m->evEnd, m->stream);
        m->evPending = true;
    }

    const uint64_t v3 = ++m->fenceValue;
    hipExternalSemaphoreSignalParams sp{};
    sp.params.fence.value = v3;
    if (m->hip.hipSignalExternalSemaphoresAsync(&m->extSem, &sp, 1, m->stream) != 0) {
        m_stats.failures++;
        outError = "hipSignalExternalSemaphoresAsync failed";
        return false;
    }

    // 3. D3D12 waits on v3 -> copies linear Flow/Mask -> Tex2D -> signals v4 -> D3D11 waits on v4
    m->d12Queue->Wait(m->d12Fence.Get(), v3);
    ID3D12CommandList* outLists[] = { m->d12CopyOutList.Get() };
    m->d12Queue->ExecuteCommandLists(1, outLists);
    const uint64_t v4 = ++m->fenceValue;
    m->d12Queue->Signal(m->d12Fence.Get(), v4);

    if (FAILED(m->d11Ctx4->Wait(m->d11Fence.Get(), v4))) {
        m_stats.failures++;
        outError = "D3D11 Wait fence failed";
        return false;
    }

    m_stats.runs++;
    return true;
}

bool RifeHipRdna4::WaitIdle() {
    if (!m_ready) return false;
    m->hip.hipStreamSynchronize(m->stream);
    m->waitD12Cpu();
    if (m->evPending && m->hip.hipEventQuery(m->evEnd) == 0) {
        float ms = 0.0f;
        if (m->hip.hipEventElapsedTime(&ms, m->evStart, m->evEnd) == 0 && ms > 0.0f) {
            m_stats.lastGpuMs = ms;
            m->gpuMsSum += ms;
            m->gpuMsSamples++;
            m_stats.avgGpuMs = static_cast<float>(m->gpuMsSum / static_cast<double>(m->gpuMsSamples));
        }
        m->evPending = false;
    }
    return true;
}

} // namespace alvr_rife
