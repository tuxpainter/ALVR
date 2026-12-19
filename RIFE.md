# ALVR Windows RIFE (DirectML)

This branch of [ALVR](https://github.com/alvr-org/ALVR) adds **RIFE 4.26 neural frame generation** directly inside ALVR's Windows SteamVR driver (`alvr_server_openvr` / `vrcompositor.exe`) using Windows 11's built-in **DirectML** (`DirectML.dll`).

## Why this architecture
- **Works with Easy Anti-Cheat games (e.g. VRChat on Windows):** Runs entirely inside SteamVR's `vrcompositor.exe` process via ALVR's `IVRDriverDirectModeComponent`—never injects DLLs into the game process and does not require OpenComposite.
- **Native AMD RDNA 4 FP8+FP16 WMMA + HIP Graph fast path (`gfx1200` RX 9060 XT & `gfx1201` RX 9070 / R9700):** Dynamically loads `amdhip64_7.dll` directly from AMD's stock Windows Adrenalin driver (zero ROCm SDK install needed for end users), executes custom Wave32 `v_wmma_f32_16x16x16_fp8_fp8` + `v_cvt_pk_fp8_f32` + sparse 4-tap `lastconv` kernels inside a single `hipGraphLaunch` with zero-copy D3D11/D3D12 fence & linear-buffer interop.
- **Universal DirectML fallback (AMD RDNA 3 / NVIDIA / Intel):** Automatically falls back to Windows 11's built-in `DirectML.dll` FP16 graphs on any non-RDNA 4 GPU (or when `ALVR_RIFE_BACKEND=dml` is set).
- **RIFE 4.26 for VRChat:** Uses Practical-RIFE 4.26 (`Head` feature encoder + 5-scale `[16, 8, 4, 2, 1]` `IFBlock` pyramid with identity-folded `ResConv` blocks + `PixelShuffle(2)`), dramatically improving stylized/anime avatar lines, hair, fast hand motion, occlusion boundaries, and UI text over older RIFE 4.4—while keeping VRAM lean (~120–185 MB, safe for 8 GB RX 9060 XT).
- **Stock ALVR headset client:** Every output frame (synthetic and real) is rotated to a real tracking sample from ALVR's `PoseHistory` and stamped with its real timestamp, so stock Quest / Quest Pro ALVR clients work out of the box (including eye/face tracking and eye-tracked foveation).

## How it works
1. **Fixed-multiplier game pacing (`x2` or `x3`):** Reports `refresh_rate / multiplier` (e.g. `45 Hz` for a `90 Hz` Quest Pro) to SteamVR and paces `WaitForVSync()` accordingly so the game delivers steady real frame pairs `(A, B)` without SteamVR reprojection duplicates.
2. **Pre-RIFE head-rotation alignment (`CSPrep`):** Rotates frame `A` into frame `B`'s camera before running RIFE so head turns never create flow artifacts; uncovered edges fall back to `B`.
3. **RIFE 4.26 Neural Estimator (`RifeHipRdna4` / `RifeDirectML`):** On AMD RDNA 4 (`gfx1200`/`gfx1201`), runs the entire stereo RIFE 4.26 network in a single HIP Graph with native FP8 E4M3 WMMA in all 40 `convblock` layers, FP16 WMMA in `Head`/`conv0`, and sparse 4-tap `lastconv` (`tools/build_rdna4_hsaco.py`). On other GPUs, falls back cleanly to fused DirectML FP16 graphs. Loads any `AFXRIFE2` model (`4.26`, `4.25`, `4.25-lite`, `4.22-lite`) exported with `tools/export_rife_weights.py`.
4. **Full-resolution Catmull-Rom synthesis + pose re-stamp (`RifeFrameGen`):** Warps full-resolution stereo textures using RIFE's flow + blend mask with a still-pixel sharpness gate, rotates every output (`S(A,B,t)` and `B`) to the newest real tracking sample (one-sample-in-hand rule), then feeds ALVR's normal color correction, foveated encoding, and AMF/NVENC/VPL encoder at full refresh rate (`90 Hz`).

## Verified performance (AMD Radeon AI PRO R9700, Windows 11)
Measured with `tools\run_rife_test.ps1` at Quest Pro stereo resolution (`3840x1920`, `1920x1920` per eye):

| Scale | Per-eye net | Backend | Steady-state GPU (2 eyes) | End-to-end wall | `t=0.5` err (80 px shift) |
|---|---:|---|---:|---:|---:|
| **`0.40` (default)** | `768x768` | **RDNA 4 HIP FP8+FP16 WMMA** | **`2.22 ms`** | **`3.01 ms/frame`** | **`0.47 px`** |
| **`0.40`** | `768x768` | DirectML FP16 fallback | `2.57 ms` | `3.19 ms/frame` | `0.37 px` |
| **`0.50`** | `960x960` | **RDNA 4 HIP FP8+FP16 WMMA** | **`2.99 ms`** | **`3.76 ms/frame`** | **`0.43 px`** |
| **`0.50`** | `960x960` | DirectML FP16 fallback | `3.85 ms` | `4.40 ms/frame` | `0.60 px` |

On an **RX 9060 XT (`gfx1200`)**, the embedded `gfx1200` FP8+FP16 WMMA binary runs out of the box with no extra install (~3.0–3.5 ms est. at default `0.40` / `768x768`, ~120 MB VRAM).

## Usage (Quest Pro / Quest 3 + VRChat)
1. Launch `ALVR Dashboard.exe` from `build\alvr_streamer_windows\`.
2. In **Settings → Video**:
   - Set **Preferred FPS** to `90 Hz` (or `72 Hz`).
   - Enable **RIFE frame generation (DirectML)**:
     - **Multiplier:** `2` (`45 -> 90 Hz`) or `3` (`30 -> 90 Hz`).
     - **Neural resolution scale:** `0.4` default (smooth on RX 9060 XT / 8 GB GPUs and fast on R9700); raise to `0.5` on high-end GPUs or lower to `0.35` for very heavy VRChat worlds.
     - **Weights file path:** leave blank (auto-loads bundled `rife426.afxw` next to `driver_alvr_server.dll`).
   - Use **HEVC 10-bit** (AMF) on Quest Pro; wired USB via `ADBForwarder` is recommended for high-bitrate 90 fps streaming.
3. Restart SteamVR when prompted and launch VRChat normally. Check the ALVR log for `[RIFE] Initialized` and periodic `[RIFE] ... DML GPU avg=...ms` lines.

## Building & testing on Windows
```powershell
# Standalone DirectML RIFE 4.26 GPU accuracy & speed test (tests scale 0.50 and 0.40):
powershell -ExecutionPolicy Bypass -File tools\run_rife_test.ps1

# Full ALVR Windows streamer build (produces build\alvr_streamer_windows\):
powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1
```

See [THIRD_PARTY_RIFE.md](THIRD_PARTY_RIFE.md) for MIT license notices (Practical-RIFE 4.26, vs-rife, AirFrameXR).
