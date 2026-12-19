# Third-party notices for RIFE DirectML frame generation

This branch of [ALVR](https://github.com/alvr-org/ALVR) (MIT) adds Windows DirectML neural frame generation using Practical-RIFE 4.26:

- **RIFE (Practical-RIFE)** — MIT License, by Zhewei Huang et al. ("Real-Time Intermediate Flow Estimation for Video Frame Interpolation", ECCV 2022). Model weights (`rife426.afxw`) are converted from the published RIFE 4.26 checkpoint (`flownet_v4.26.pkl`).
- **vs-rife** — MIT License, by HolyWu. Hosts the RIFE 4.26 weights checkpoint (`flownet_v4.26.pkl`, SHA-256 `45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f`) and `IFNet_HDv3_v4_26.py` reference implementation.
- **AirFrameXR** — MIT License, by jfbobier ([`jfbobier/AirFrameXR`](https://github.com/jfbobier/AirFrameXR)). The deterministic pure-stdlib weight export approach, 3x3 parity rewrite of `ConvTranspose2d`, pre-RIFE head-rotation alignment, full-resolution Catmull-Rom + still-gate synthesis shader design, and fixed-multiplier pacing + one-sample-in-hand pose stamping rules are adapted from AirFrameXR's MIT-licensed implementation.
