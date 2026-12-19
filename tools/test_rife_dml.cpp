// Standalone Windows GPU verification + benchmark for RifeDirectML + RifeFrameGen.
// Verifies:
//   1. AFXRIFE2 weights (e.g. RIFE 4.26 rife426.afxw) load cleanly into DirectML FP16 graphs.
//   2. Motion interpolation places a moving bright block accurately at t=0.5, t=1/3, and t=2/3.
//   3. Measures real GPU ms at Quest Pro stereo resolution (3840x1920 = 1920x1920 per eye).

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "../alvr/server_openvr/cpp/platform/win32/RifeFrameGen.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <d3d11.h>
#include <string>
#include <vector>
#include <wrl/client.h>

using Microsoft::WRL::ComPtr;

static void drawTestFrame(
    std::vector<uint8_t>& rgba,
    int sbsW,
    int sbsH,
    int boxCenterX,
    int boxCenterY,
    int boxHalfSize
) {
    const int eyeW = sbsW / 2;
    for (int y = 0; y < sbsH; ++y) {
        for (int e = 0; e < 2; ++e) {
            for (int x = 0; x < eyeW; ++x) {
                const int px = e * eyeW + x;
                const size_t idx = (static_cast<size_t>(y) * sbsW + px) * 4;
                // Subtle textured dark background so optical flow has clean reference outside box.
                uint8_t bg = static_cast<uint8_t>(20 + ((x / 64 + y / 64) & 1) * 12);
                uint8_t r = bg, g = bg, b = static_cast<uint8_t>(bg + 8);
                if (std::abs(x - boxCenterX) <= boxHalfSize && std::abs(y - boxCenterY) <= boxHalfSize) {
                    r = 240;
                    g = 220;
                    b = 40;
                }
                rgba[idx + 0] = r;
                rgba[idx + 1] = g;
                rgba[idx + 2] = b;
                rgba[idx + 3] = 255;
            }
        }
    }
}

static double findBrightCentroidX(const uint8_t* rgba, int sbsW, int sbsH, int eye, int pitch) {
    const int eyeW = sbsW / 2;
    const int xStart = eye * eyeW;
    double sumX = 0.0;
    double sumW = 0.0;
    for (int y = 0; y < sbsH; ++y) {
        const uint8_t* row = rgba + static_cast<size_t>(y) * pitch;
        for (int x = 0; x < eyeW; ++x) {
            const uint8_t* p = row + static_cast<size_t>(xStart + x) * 4;
            if (p[0] > 160 && p[1] > 140 && p[2] < 100) {
                sumX += static_cast<double>(x);
                sumW += 1.0;
            }
        }
    }
    return sumW > 0.0 ? (sumX / sumW) : -1.0;
}

int wmain(int argc, wchar_t** argv) {
    const wchar_t* weightsPath = (argc > 1) ? argv[1] : L"alvr\\server_openvr\\rife\\rife426.afxw";
    const int sbsW = (argc > 2) ? _wtoi(argv[2]) : 3840; // 1920x1920 per eye (Quest Pro)
    const int sbsH = (argc > 3) ? _wtoi(argv[3]) : 1920;
    const float scale = (argc > 4) ? static_cast<float>(_wtof(argv[4])) : 0.5f;

    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_1;
    HRESULT hr = D3D11CreateDevice(
        nullptr,
        D3D_DRIVER_TYPE_HARDWARE,
        nullptr,
        0,
        nullptr,
        0,
        D3D11_SDK_VERSION,
        &dev,
        &fl,
        &ctx
    );
    if (FAILED(hr)) {
        std::fprintf(stderr, "D3D11CreateDevice failed: 0x%08X\n", static_cast<unsigned>(hr));
        return 1;
    }

    alvr_rife::RifeFrameGenConfig cfg;
    cfg.multiplier = 2;
    cfg.neuralScale = scale;
    cfg.weightsPath = weightsPath;

    alvr_rife::RifeFrameGen fg;
    std::string err;
    if (!fg.Init(dev.Get(), ctx.Get(), sbsW, sbsH, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, cfg, err)) {
        std::fprintf(stderr, "RifeFrameGen::Init failed: %s\n", err.c_str());
        return 2;
    }
    std::printf("Initialized: %s\n", fg.Stats().rife.info);

    // Create source A, source B, destination composition RTV, and CPU readback texture.
    D3D11_TEXTURE2D_DESC td{};
    td.Width = static_cast<UINT>(sbsW);
    td.Height = static_cast<UINT>(sbsH);
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;

    const int eyeW = sbsW / 2;
    const int boxY = sbsH / 2;
    const int boxHalf = std::max(32, eyeW / 16);
    const int xA = eyeW / 2 - 40;
    const int xB = eyeW / 2 + 40;

    std::vector<uint8_t> pixelsA(static_cast<size_t>(sbsW) * sbsH * 4);
    std::vector<uint8_t> pixelsB(static_cast<size_t>(sbsW) * sbsH * 4);
    drawTestFrame(pixelsA, sbsW, sbsH, xA, boxY, boxHalf);
    drawTestFrame(pixelsB, sbsW, sbsH, xB, boxY, boxHalf);

    D3D11_SUBRESOURCE_DATA initA{ pixelsA.data(), static_cast<UINT>(sbsW * 4), 0 };
    D3D11_SUBRESOURCE_DATA initB{ pixelsB.data(), static_cast<UINT>(sbsW * 4), 0 };

    ComPtr<ID3D11Texture2D> texA, texB, texOut, texStaging;
    ComPtr<ID3D11RenderTargetView> rtvOut;
    if (FAILED(dev->CreateTexture2D(&td, &initA, &texA))
        || FAILED(dev->CreateTexture2D(&td, &initB, &texB))
        || FAILED(dev->CreateTexture2D(&td, nullptr, &texOut))
        || FAILED(dev->CreateRenderTargetView(texOut.Get(), nullptr, &rtvOut))) {
        std::fprintf(stderr, "Failed creating test textures\n");
        return 3;
    }

    D3D11_TEXTURE2D_DESC sd = td;
    sd.Usage = D3D11_USAGE_STAGING;
    sd.BindFlags = 0;
    sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(dev->CreateTexture2D(&sd, nullptr, &texStaging))) {
        std::fprintf(stderr, "Failed creating staging texture\n");
        return 4;
    }

    vr::HmdRect2_t proj[2]{};
    for (int e = 0; e < 2; ++e) {
        proj[e].vTopLeft.v[0] = -1.0f;
        proj[e].vBottomRight.v[0] = 1.0f;
        proj[e].vTopLeft.v[1] = -1.0f;
        proj[e].vBottomRight.v[1] = 1.0f;
    }
    const float qIdent[4] = { 0.0f, 0.0f, 0.0f, 1.0f };

    // Warmup + correctness checks at t = 0.5, 1/3, 2/3
    if (!fg.Ingest(texA.Get(), qIdent, proj, err) || !fg.Ingest(texB.Get(), qIdent, proj, err)) {
        std::fprintf(stderr, "Ingest failed: %s\n", err.c_str());
        return 5;
    }
    const float testTs[3] = { 0.5f, 1.0f / 3.0f, 2.0f / 3.0f };
    for (float tt : testTs) {
        if (!fg.Render(true, tt, qIdent, proj, texOut.Get(), rtvOut.Get(), err)) {
            std::fprintf(stderr, "Render(t=%.3f) failed: %s\n", tt, err.c_str());
            return 6;
        }
        ctx->CopyResource(texStaging.Get(), texOut.Get());
        ctx->Flush();

        D3D11_MAPPED_SUBRESOURCE mapped{};
        if (FAILED(ctx->Map(texStaging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
            std::fprintf(stderr, "Map failed\n");
            return 7;
        }
        const double cxL = findBrightCentroidX(static_cast<const uint8_t*>(mapped.pData), sbsW, sbsH, 0, mapped.RowPitch);
        const double cxR = findBrightCentroidX(static_cast<const uint8_t*>(mapped.pData), sbsW, sbsH, 1, mapped.RowPitch);
        ctx->Unmap(texStaging.Get(), 0);

        const double expected = xA + tt * (xB - xA);
        std::printf(
            "t=%.3f check (xA=%d, xB=%d, expected=%.2f): left=%.2f, right=%.2f (err=%.2f px)\n",
            tt,
            xA,
            xB,
            expected,
            cxL,
            cxR,
            std::max(std::fabs(cxL - expected), std::fabs(cxR - expected))
        );

        const bool okPos = (std::fabs(cxL - expected) < 8.0) && (std::fabs(cxR - expected) < 8.0);
        if (!okPos) {
            std::fprintf(stderr, "FAIL: interpolated centroid too far from expected at t=%.3f!\n", tt);
            return 8;
        }
    }
    D3D11_MAPPED_SUBRESOURCE mapped{};

    // Benchmark 30 full frames (Ingest + RIFE DirectML + full-res Catmull-Rom synth)
    constexpr int kIters = 30;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        ID3D11Texture2D* src = (i & 1) ? texB.Get() : texA.Get();
        if (!fg.Ingest(src, qIdent, proj, err)
            || !fg.Render(true, 0.5f, qIdent, proj, texOut.Get(), rtvOut.Get(), err)) {
            std::fprintf(stderr, "Bench iter %d failed: %s\n", i, err.c_str());
            return 9;
        }
    }
    fg.WaitIdle();
    ctx->CopyResource(texStaging.Get(), texOut.Get());
    if (SUCCEEDED(ctx->Map(texStaging.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
        ctx->Unmap(texStaging.Get(), 0);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double wallMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
    const auto st = fg.Stats();
    std::printf(
        "PASS! Stereo %dx%d (scale=%.2f): wall=%.2f ms/frame | DML GPU avg=%.2f ms (last=%.2f ms)\n",
        sbsW,
        sbsH,
        scale,
        wallMs,
        st.rife.avgGpuMs,
        st.rife.lastGpuMs
    );
    return 0;
}
