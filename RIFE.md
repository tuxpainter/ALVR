# ALVR Windows RIFE (DirectML)

This branch of [ALVR](https://github.com/alvr-org/ALVR) adds **RIFE 4.26 neural frame generation** directly inside ALVR's Windows SteamVR driver (`alvr_server_openvr` / `vrcompositor.exe`) using Windows 11's built-in **DirectML** (`DirectML.dll`).

## Why this architecture
- **Works with Easy Anti-Cheat games (e.g. VRChat on Windows):** Runs entirely inside SteamVR's `vrcompositor.exe` process via ALVR's `IVRDriverDirectModeComponent`—never injects DLLs into the game process and does not require OpenComposite.
- **RIFE 4.26 for VRChat:** Uses Practical-RIFE 4.26 (`Head` feature encoder + 5-scale `[16, 8, 4, 2, 1]` `IFBlock` pyramid with `ResConv` residual blocks + `PixelShuffle(2)`), which dramatically improves stylized/anime avatar lines, hair, fast hand motion, occlusion boundaries, and UI text over older RIFE 4.4—while keeping all channel widths multiples of 16 for RDNA 4 WMMA and ~120–185 MB VRAM (safe for 8 GB GPUs like the RX 9060 XT).
- **AMD / NVIDIA / Intel native (zero external ML runtime):** Uses `DirectML.dll` from `System32` with fused NHWC FP16 `IDMLDevice1::CompileGraph` blocks and zero-copy D3D11↔D3D12 shared `Texture2D` + `Fence` interop. No Python, TensorRT, CUDA, or ROCm required at runtime.
- **Stock ALVR headset client:** Every output frame (synthetic and real) is rotated to a real tracking sample from ALVR's `PoseHistory` and stamped with its real timestamp, so stock Quest / Quest Pro ALVR clients work out of the box (including eye/face tracking and eye-tracked foveation).

## How it works
1. **Fixed-multiplier game pacing (`x2` or `x3`):** Reports `refresh_rate / multiplier` (e.g. `45 Hz` for a `90 Hz` Quest Pro) to SteamVR and paces `WaitForVSync()` accordingly so the game delivers steady real frame pairs `(A, B)` without SteamVR reprojection duplicates.
2. **Pre-RIFE head-rotation alignment (`CSPrep`):** Rotates frame `A` into frame `B`'s camera before running RIFE so head turns never create flow artifacts; uncovered edges fall back to `B`.
3. **DirectML RIFE 4.26 (`RifeDirectML`):** Runs the `Head` feature encoder + 5-scale `IFNet` pyramid with hybrid stereo batching (`batch=2` for `Head` and levels `< 832 px`, `batch=1` for fine levels `>= 832 px` to avoid DirectML's `batch=2` metacommand cliff on RDNA 4 and keep VRAM lean). Also loads any `AFXRIFE2` model (`4.26`, `4.25`, `4.25-lite`, `4.22-lite`) exported with `tools/export_rife_weights.py`.
4. **Full-resolution Catmull-Rom synthesis + pose re-stamp (`RifeFrameGen`):** Warps full-resolution stereo textures using RIFE's flow + blend mask with a still-pixel sharpness gate, rotates every output (`S(A,B,t)` and `B`) to the newest real tracking sample (one-sample-in-hand rule), then feeds ALVR's normal color correction, foveated encoding, and AMF/NVENC/VPL encoder at full refresh rate (`90 Hz`).

## Verified performance (AMD Radeon AI PRO R9700, Windows 11)
Measured with `tools\run_rife_test.ps1` at Quest Pro stereo resolution (`3840x1920`, `1920x1920` per eye):

| Scale | Per-eye net | DML GPU avg (2 eyes) | End-to-end wall | `t=0.5` motion err (80 px shift) | Recommended GPU tier |
|---|---:|---:|---:|---:|---|
| **`0.40` (default)** | `768x768` | **`2.65 ms`** (`2.56 ms` last) | **`3.25 ms/frame`** | **`0.36 px`** | RX 9060 XT (~4–4.5 ms est.) & all RDNA 4 / RTX |
| **`0.50`** | `960x960` | **`3.95 ms`** (`3.76 ms` last) | **`4.48 ms/frame`** | **`0.60 px`** | RX 9070 / 9070 XT / R9700 / RTX 4080+ |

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
