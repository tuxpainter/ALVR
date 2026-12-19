# ALVR Windows RIFE (DirectML)

This fork of [ALVR](https://github.com/alvr-org/ALVR) adds **RIFE 4.4 neural frame generation** directly inside ALVR's Windows SteamVR driver (`alvr_server_openvr` / `vrcompositor.exe`) using Windows 11's built-in **DirectML** (`DirectML.dll`).

## Why this architecture
- **Works with Easy Anti-Cheat games (e.g. VRChat on Windows):** Runs entirely inside SteamVR's `vrcompositor.exe` process via ALVR's `IVRDriverDirectModeComponent`—never injects DLLs into the game process and does not require OpenComposite.
- **AMD / NVIDIA / Intel native (zero external ML runtime):** Uses `DirectML.dll` from `System32` with fused NHWC FP16 `IDMLDevice1::CompileGraph` blocks and zero-copy D3D11↔D3D12 shared `Texture2D` + `Fence` interop. No Python, TensorRT, CUDA, or ROCm required at runtime.
- **Stock ALVR headset client:** Every output frame (synthetic and real) is rotated to a real tracking sample from ALVR's `PoseHistory` and stamped with its real timestamp, so stock Quest / Quest Pro ALVR clients work out of the box (including eye/face tracking and eye-tracked foveation).

## How it works
1. **Fixed-multiplier game pacing (`x2` or `x3`):** Reports `refresh_rate / multiplier` (e.g. `45 Hz` for a `90 Hz` Quest Pro) to SteamVR and paces `WaitForVSync()` accordingly so the game delivers steady real frame pairs `(A, B)` without SteamVR reprojection duplicates.
2. **Pre-RIFE head-rotation alignment (`CSPrep`):** Rotates frame `A` into frame `B`'s camera before running RIFE 4.4 so head turns never create flow artifacts; uncovered edges fall back to `B`.
3. **DirectML RIFE 4.4 (`RifeDirectML`):** Runs the 4-block RIFE 4.4 `IFNet` per eye (`batch=1`, avoiding DirectML's `batch=2` metacommand cliff on RDNA 4 at `>= 832x832`) at `neural_scale` (default `0.5`) of single-eye resolution.
4. **Full-resolution Catmull-Rom synthesis + pose re-stamp (`RifeFrameGen`):** Warps full-resolution stereo textures using RIFE's flow + blend mask with a still-pixel sharpness gate, rotates every output (`S(A,B,t)` and `B`) to the newest real tracking sample (one-sample-in-hand rule), then feeds ALVR's normal color correction, foveated encoding, and AMF/NVENC/VPL encoder at full refresh rate (`90 Hz`).

## Verified performance (AMD Radeon AI PRO R9700, Windows 11)
Measured with `tools\run_rife_test.ps1` at Quest Pro stereo resolution (`3840x1920`, `1920x1920` per eye, `neural_scale = 0.50`, `960x960` per eye network):
- **DirectML GPU time (both eyes):** `2.90 ms` avg (`2.73 ms` last)
- **Full end-to-end wall time** (Ingest + `CSPrep` + D3D11↔D3D12 sync + DirectML RIFE 4.4 + `3840x1920` Catmull-Rom synth): `3.45 ms/frame`
- **Motion accuracy (80 px shift `x=920 -> 1000`, expected `960.0`):** `959.61` left / `959.61` right (`0.39 px` error)

## Usage (Quest Pro + VRChat)
1. Launch `ALVR Dashboard.exe` from `build\alvr_streamer_windows\`.
2. In **Settings → Video**:
   - Set **Preferred FPS** to `90 Hz` (or `72 Hz`).
   - Enable **RIFE frame generation (DirectML)**:
     - **Multiplier:** `2` (`45 -> 90 Hz`) or `3` (`30 -> 90 Hz`).
     - **Neural resolution scale:** `0.5` (lower to `0.35–0.4` on slower GPUs).
     - **Weights file path:** leave blank (auto-loads bundled `rife44.afxw` next to `driver_alvr_server.dll`).
   - Use **HEVC 10-bit** (AMF) on Quest Pro; wired USB via `ADBForwarder` is recommended for high-bitrate 90 fps streaming.
3. Restart SteamVR when prompted and launch VRChat normally. Check the ALVR log for `[RIFE] Initialized` and periodic `[RIFE] ... DML GPU avg=...ms` lines.

## Building & testing on Windows
```powershell
# Standalone DirectML RIFE 4.4 GPU accuracy & speed test:
powershell -ExecutionPolicy Bypass -File tools\run_rife_test.ps1

# Full ALVR Windows streamer build (produces build\alvr_streamer_windows\):
powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1
```

See [THIRD_PARTY_RIFE.md](THIRD_PARTY_RIFE.md) for MIT license notices (RIFE 4.4, vs-rife, AirFrameXR).
