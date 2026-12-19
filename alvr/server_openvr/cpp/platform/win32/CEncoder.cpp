#include "CEncoder.h"

#include "alvr_server/Logger.h"
#include "alvr_server/bindings.h"

#include <chrono>
#include <cmath>
#include <d3d11_4.h>
#include <filesystem>
#include <mmsystem.h>

namespace {

std::wstring utf8ToWide(const char* s) {
    if (!s || !s[0]) return {};
    int len = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (len <= 1) return {};
    std::wstring out(static_cast<size_t>(len - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, out.data(), len);
    return out;
}

std::wstring resolveRifeWeightsPath() {
    namespace fs = std::filesystem;
    const auto* s = Settings_Instance();
    if (s && s->m_rifeWeightsPath[0]) {
        std::wstring custom = utf8ToWide(s->m_rifeWeightsPath);
        if (!custom.empty() && fs::exists(custom)) {
            return custom;
        }
    }

    // Check next to driver_alvr_server.dll first.
    HMODULE selfMod = nullptr;
    if (GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&resolveRifeWeightsPath),
            &selfMod
        )) {
        wchar_t modPath[MAX_PATH]{};
        if (GetModuleFileNameW(selfMod, modPath, MAX_PATH) > 0) {
            fs::path p = fs::path(modPath).parent_path() / L"rife426.afxw";
            if (fs::exists(p)) return p.wstring();
        }
    }

    if (g_driverRootDir && g_driverRootDir[0]) {
        fs::path root = utf8ToWide(g_driverRootDir);
        fs::path p1 = root / L"bin" / L"win64" / L"rife426.afxw";
        if (fs::exists(p1)) return p1.wstring();
        fs::path p2 = root / L"rife426.afxw";
        if (fs::exists(p2)) return p2.wstring();
    }

    return L"rife426.afxw";
}

// Extract unit quaternion (x, y, z, w) from OpenVR 3x4 pose matrix (fallback if PoseHistory misses).
void quatFromHmdMatrix(const vr::HmdMatrix34_t& m, float q[4]) {
    const float tr = m.m[0][0] + m.m[1][1] + m.m[2][2];
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q[3] = 0.25f * s;
        q[0] = (m.m[2][1] - m.m[1][2]) / s;
        q[1] = (m.m[0][2] - m.m[2][0]) / s;
        q[2] = (m.m[1][0] - m.m[0][1]) / s;
    } else if (m.m[0][0] > m.m[1][1] && m.m[0][0] > m.m[2][2]) {
        const float s = std::sqrt(1.0f + m.m[0][0] - m.m[1][1] - m.m[2][2]) * 2.0f;
        q[3] = (m.m[2][1] - m.m[1][2]) / s;
        q[0] = 0.25f * s;
        q[1] = (m.m[0][1] + m.m[1][0]) / s;
        q[2] = (m.m[0][2] + m.m[2][0]) / s;
    } else if (m.m[1][1] > m.m[2][2]) {
        const float s = std::sqrt(1.0f + m.m[1][1] - m.m[0][0] - m.m[2][2]) * 2.0f;
        q[3] = (m.m[0][2] - m.m[2][0]) / s;
        q[0] = (m.m[0][1] + m.m[1][0]) / s;
        q[1] = 0.25f * s;
        q[2] = (m.m[1][2] + m.m[2][1]) / s;
    } else {
        const float s = std::sqrt(1.0f + m.m[2][2] - m.m[0][0] - m.m[1][1]) * 2.0f;
        q[3] = (m.m[1][0] - m.m[0][1]) / s;
        q[0] = (m.m[0][2] + m.m[2][0]) / s;
        q[1] = (m.m[1][2] + m.m[2][1]) / s;
        q[2] = 0.25f * s;
    }
}

} // namespace

CEncoder::CEncoder()
    : m_bExiting(false)
    , m_targetTimestampNs(0) {
    m_encodeFinished.Set();
}

CEncoder::~CEncoder() {
    if (m_rifeFrameGen) {
        m_rifeFrameGen->Shutdown();
        m_rifeFrameGen.reset();
    }
    if (m_videoEncoder) {
        m_videoEncoder->Shutdown();
        m_videoEncoder.reset();
    }
}

void CEncoder::SetPoseHistory(std::shared_ptr<PoseHistory> poseHistory) {
    m_poseHistory = std::move(poseHistory);
}

void CEncoder::Initialize(std::shared_ptr<CD3DRender> d3dRender) {
    // Enable D3D11 multithread protection so RIFE output loop and SteamVR Present can share the device safely.
    if (d3dRender && d3dRender->GetDevice()) {
        ComPtr<ID3D11Multithread> mt;
        if (SUCCEEDED(d3dRender->GetDevice()->QueryInterface(IID_PPV_ARGS(&mt)))) {
            mt->SetMultithreadProtected(TRUE);
        }
    }

    m_FrameRender = std::make_shared<FrameRender>(d3dRender);
    m_FrameRender->Startup();
    uint32_t encoderWidth, encoderHeight;
    m_FrameRender->GetEncodingResolution(&encoderWidth, &encoderHeight);

    // Initialize DirectML RIFE 4.4 frame generator if enabled in settings.
    const auto* settings = Settings_Instance();
    if (settings && settings->m_enableRifeFrameGen && m_FrameRender->GetCompositionTexture()) {
        D3D11_TEXTURE2D_DESC compDesc{};
        m_FrameRender->GetCompositionTexture()->GetDesc(&compDesc);

        alvr_rife::RifeFrameGenConfig cfg;
        cfg.multiplier = std::clamp<int>(static_cast<int>(settings->m_rifeMultiplier), 2, 3);
        cfg.neuralScale = std::clamp(settings->m_rifeNeuralScale, 0.25f, 0.75f);
        cfg.weightsPath = resolveRifeWeightsPath();

        auto fg = std::make_unique<alvr_rife::RifeFrameGen>();
        std::string err;
        if (fg->Init(
                d3dRender->GetDevice(),
                d3dRender->GetContext(),
                static_cast<int>(compDesc.Width),
                static_cast<int>(compDesc.Height),
                compDesc.Format,
                cfg,
                err
            )) {
            Info(
                "[RIFE] Initialized (%dx, scale=%.2f): %s\n",
                cfg.multiplier,
                cfg.neuralScale,
                fg->Stats().rife.info
            );
            m_rifeFrameGen = std::move(fg);
            m_rifeActive.store(true, std::memory_order_release);
        } else {
            Warn("[RIFE] Disabled (init failed: %s) — falling back to normal ALVR streaming\n", err.c_str());
            m_rifeActive.store(false, std::memory_order_release);
        }
    }

    Exception vplException;
    Exception vceException;
    Exception nvencException;
#ifdef ALVR_GPL
    Exception swException;

    if (Settings_Instance()->m_forceSwEncoding) {
        try {
            Debug("Try to use VideoEncoderSW.\n");
            m_videoEncoder
                = std::make_shared<VideoEncoderSW>(d3dRender, encoderWidth, encoderHeight);
            m_videoEncoder->Initialize();
            return;
        } catch (Exception e) {
            swException = e;
        }
    }
#endif

    try {
        Debug("Try to use VideoEncoderAMF.\n");
        m_videoEncoder = std::make_shared<VideoEncoderAMF>(d3dRender, encoderWidth, encoderHeight);
        m_videoEncoder->Initialize();
        return;
    } catch (Exception e) {
        vceException = e;
    }
    try {
        Debug("Try to use VideoEncoderNVENC.\n");
        m_videoEncoder
            = std::make_shared<VideoEncoderNVENC>(d3dRender, encoderWidth, encoderHeight);
        m_videoEncoder->Initialize();
        return;
    } catch (Exception e) {
        nvencException = e;
    }
    try {
        Debug("Try to use VideoEncoderVPL.\n");
        m_videoEncoder = std::make_shared<VideoEncoderVPL>(d3dRender, encoderWidth, encoderHeight);
        m_videoEncoder->Initialize();
        return;
    } catch (Exception e) {
        vplException = e;
    }
#ifdef ALVR_GPL
    try {
        Debug("Try to use VideoEncoderSW.\n");
        m_videoEncoder = std::make_shared<VideoEncoderSW>(d3dRender, encoderWidth, encoderHeight);
        m_videoEncoder->Initialize();
        return;
    } catch (Exception e) {
        swException = e;
    }
    throw MakeException(
        "All VideoEncoder are not available. VCE: %s, NVENC: %s, VPL: %s, SW: %s",
        vceException.what(),
        nvencException.what(),
        vplException.what(),
        swException.what()
    );
#else
    throw MakeException(
        "All VideoEncoder are not available. VCE: %s, NVENC: %s, VPL: %s",
        vceException.what(),
        nvencException.what(),
        vplException.what()
    );
#endif
}

void CEncoder::SetViewParams(
    vr::HmdRect2_t projLeft,
    vr::HmdMatrix34_t eyeToHeadLeft,
    vr::HmdRect2_t projRight,
    vr::HmdMatrix34_t eyeToHeadRight
) {
    std::lock_guard<std::mutex> lock(m_d3dMutex);
    m_FrameRender->SetViewParams(projLeft, eyeToHeadLeft, projRight, eyeToHeadRight);
}

bool CEncoder::CopyToStaging(
    ID3D11Texture2D* pTexture[][2],
    vr::VRTextureBounds_t bounds[][2],
    vr::HmdMatrix34_t poses[],
    int layerCount,
    bool recentering,
    uint64_t presentationTime,
    uint64_t targetTimestampNs,
    const std::string& message,
    const std::string& debugText
) {
    if (m_rifeActive.load(std::memory_order_acquire) && m_rifeFrameGen) {
        float renderQuat[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        if (m_poseHistory) {
            if (auto pose = m_poseHistory->GetPoseAt(targetTimestampNs)) {
                renderQuat[0] = pose->motion.pose.orientation.x;
                renderQuat[1] = pose->motion.pose.orientation.y;
                renderQuat[2] = pose->motion.pose.orientation.z;
                renderQuat[3] = pose->motion.pose.orientation.w;
            } else if (layerCount > 0) {
                quatFromHmdMatrix(poses[0], renderQuat);
            }
        } else if (layerCount > 0) {
            quatFromHmdMatrix(poses[0], renderQuat);
        }

        {
            std::lock_guard<std::mutex> d3dLock(m_d3dMutex);
            m_FrameRender->Startup();
            if (!m_FrameRender->RenderComposition(
                    pTexture, bounds, poses, layerCount, recentering, message, debugText
                )) {
                return false;
            }
            std::string err;
            if (!m_rifeFrameGen->Ingest(
                    m_FrameRender->GetCompositionTexture().Get(),
                    renderQuat,
                    m_FrameRender->GetViewProj(),
                    err
                )) {
                Warn("[RIFE] Ingest failed: %s\n", err.c_str());
                return false;
            }
        }

        {
            std::lock_guard<std::mutex> sigLock(m_rifeSignalMutex);
            m_presentationTime = presentationTime;
            m_lastIngestedTs = targetTimestampNs;
            std::memcpy(m_lastIngestedQuat, renderQuat, sizeof(renderQuat));
            m_ingestedSeq++;
        }
        m_rifeSignalCv.notify_one();
        return true;
    }

    m_presentationTime = presentationTime;
    m_targetTimestampNs = targetTimestampNs;
    m_FrameRender->Startup();

    m_FrameRender->RenderFrame(
        pTexture, bounds, poses, layerCount, recentering, targetTimestampNs, message, debugText
    );
    return true;
}

void CEncoder::RunRifeLoop() {
    using Clock = std::chrono::steady_clock;

    const int refreshRate = std::max(30, Settings_Instance()->m_refreshRate);
    const int multiplier = std::clamp<int>(static_cast<int>(Settings_Instance()->m_rifeMultiplier), 2, 3);
    const auto periodUs = std::chrono::microseconds(1'000'000 / refreshRate);

    timeBeginPeriod(1);

    uint64_t consumedSeq = 0;
    uint64_t lastSentTs = 0;
    int pendingSynths = 0;
    int synthIdx = 0;
    bool pendingReal = false;
    uint64_t repeats = 0;
    auto lastLogTime = Clock::now();

    // Wait for first real frame before starting the 90 Hz output clock.
    {
        std::unique_lock<std::mutex> lock(m_rifeSignalMutex);
        m_rifeSignalCv.wait(lock, [&]() { return m_bExiting.load() || m_ingestedSeq > 0; });
    }

    auto nextBoundary = Clock::now();

    while (!m_bExiting.load()) {
        // Align to next display boundary.
        const uint64_t untilVsyncNs = GetDurationUntilNextVsyncNs();
        const auto now = Clock::now();
        if (untilVsyncNs > 0 && untilVsyncNs < static_cast<uint64_t>(periodUs.count()) * 1500ULL) {
            nextBoundary = now + std::chrono::nanoseconds(untilVsyncNs);
        } else {
            nextBoundary += periodUs;
            if (nextBoundary < now) {
                nextBoundary = now + periodUs;
            }
        }

        // Sleep until boundary (waking early only on exit).
        {
            std::unique_lock<std::mutex> lock(m_rifeSignalMutex);
            m_rifeSignalCv.wait_until(lock, nextBoundary, [&]() { return m_bExiting.load(); });
        }
        if (m_bExiting.load()) break;

        // If we are expecting a new real frame (schedule drained), wait briefly (up to 3 ms) for arrival
        // so slight jitter around the boundary doesn't cause an unnecessary repeat.
        uint64_t curSeq = 0;
        uint64_t fallbackTs = 0;
        float fallbackQuat[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
        {
            std::unique_lock<std::mutex> lock(m_rifeSignalMutex);
            if (pendingSynths == 0 && !pendingReal && m_ingestedSeq == consumedSeq) {
                m_rifeSignalCv.wait_for(lock, std::chrono::milliseconds(3), [&]() {
                    return m_bExiting.load() || m_ingestedSeq != consumedSeq;
                });
            }
            curSeq = m_ingestedSeq;
            fallbackTs = m_lastIngestedTs;
            std::memcpy(fallbackQuat, m_lastIngestedQuat, sizeof(fallbackQuat));
        }
        if (m_bExiting.load()) break;

        if (curSeq != consumedSeq) {
            consumedSeq = curSeq;
            pendingSynths = multiplier - 1;
            synthIdx = 0;
            pendingReal = true;
        }

        // Decide output for this boundary: synthetic (t = 1/M .. (M-1)/M), then real, else repeat real.
        bool isSynth = false;
        float t = 0.5f;
        if (pendingSynths > 0 && m_rifeFrameGen->HasPair()) {
            isSynth = true;
            t = static_cast<float>(synthIdx + 1) / static_cast<float>(multiplier);
            synthIdx++;
            pendingSynths--;
        } else if (pendingReal) {
            isSynth = false;
            pendingReal = false;
        } else {
            isSynth = false;
            repeats++;
        }

        // Stamp with the newest real Quest Pro tracking sample (one-sample-in-hand rule).
        uint64_t stampTs = fallbackTs;
        float stampQuat[4] = { fallbackQuat[0], fallbackQuat[1], fallbackQuat[2], fallbackQuat[3] };
        if (m_poseHistory) {
            if (auto sample = m_poseHistory->GetLatestForOutput(lastSentTs)) {
                stampTs = sample->targetTimestampNs;
                stampQuat[0] = sample->motion.pose.orientation.x;
                stampQuat[1] = sample->motion.pose.orientation.y;
                stampQuat[2] = sample->motion.pose.orientation.z;
                stampQuat[3] = sample->motion.pose.orientation.w;
            }
        }
        if (stampTs == 0) continue;
        lastSentTs = stampTs;

        const uint64_t presentUs = GetTimestampUs();
        ReportPresent(stampTs, 0);

        bool renderedOk = false;
        {
            std::lock_guard<std::mutex> d3dLock(m_d3dMutex);
            std::string err;
            renderedOk = m_rifeFrameGen->Render(
                isSynth,
                t,
                stampQuat,
                m_FrameRender->GetViewProj(),
                m_FrameRender->GetCompositionTexture().Get(),
                m_FrameRender->GetCompositionRTV().Get(),
                err
            );
            if (!renderedOk) {
                Warn("[RIFE] Render failed: %s\n", err.c_str());
            } else {
                m_FrameRender->RunPostProcessing(stampTs);
            }
        }

        if (!renderedOk) continue;

        ReportComposed(stampTs, 0);

        if (m_FrameRender->GetTexture() && m_videoEncoder) {
            std::lock_guard<std::mutex> d3dLock(m_d3dMutex);
            m_videoEncoder->Transmit(
                m_FrameRender->GetTexture().Get(),
                presentUs,
                stampTs,
                m_scheduler.CheckIDRInsertion()
            );
        }

        const auto afterNow = Clock::now();
        if (afterNow - lastLogTime >= std::chrono::seconds(5)) {
            lastLogTime = afterNow;
            const auto st = m_rifeFrameGen->Stats();
            Info(
                "[RIFE] ingests=%llu synths=%llu reals=%llu copies=%llu repeats=%llu errs=%llu | DML GPU last=%.2fms avg=%.2fms\n",
                st.ingests,
                st.synths,
                st.reals,
                st.copies,
                repeats,
                st.errors,
                st.rife.lastGpuMs,
                st.rife.avgGpuMs
            );
        }
    }

    timeEndPeriod(1);
}

void CEncoder::Run() {
    Debug("CEncoder: Start thread. Id=%d\n", GetCurrentThreadId());
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_MOST_URGENT);

    if (m_rifeActive.load(std::memory_order_acquire) && m_rifeFrameGen) {
        RunRifeLoop();
        return;
    }

    while (!m_bExiting) {
        m_newFrameReady.Wait();
        if (m_bExiting)
            break;

        if (m_FrameRender->GetTexture()) {
            m_videoEncoder->Transmit(
                m_FrameRender->GetTexture().Get(),
                m_presentationTime,
                m_targetTimestampNs,
                m_scheduler.CheckIDRInsertion()
            );
        }

        m_encodeFinished.Set();
    }
}

void CEncoder::Stop() {
    m_bExiting.store(true, std::memory_order_release);
    m_newFrameReady.Set();
    m_rifeSignalCv.notify_all();
    Join();
    if (m_rifeFrameGen) {
        m_rifeFrameGen->Shutdown();
        m_rifeFrameGen.reset();
    }
    m_FrameRender.reset();
}

void CEncoder::NewFrameReady() {
    if (m_rifeActive.load(std::memory_order_acquire)) {
        return;
    }
    m_encodeFinished.Reset();
    m_newFrameReady.Set();
}

void CEncoder::WaitForEncode() { m_encodeFinished.Wait(); }

void CEncoder::OnStreamStart() { m_scheduler.OnStreamStart(); }

void CEncoder::InsertIDR() { m_scheduler.InsertIDR(); }

void CEncoder::CaptureFrame() { }
