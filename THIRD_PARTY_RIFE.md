# Third-party notices for RIFE DirectML frame generation

This fork of [ALVR](https://github.com/alvr-org/ALVR) (MIT) adds Windows DirectML neural frame generation using RIFE 4.4:

- **RIFE (Practical-RIFE)** — MIT License, by Zhewei Huang et al. ("Real-Time Intermediate Flow Estimation for Video Frame Interpolation", ECCV 2022). Model weights (`rife44.afxw`) are converted from the published RIFE 4.4 checkpoint (`flownet_v4.4.pkl`).
- **vs-rife** — MIT License, by HolyWu. Hosts the pinned RIFE 4.4 weights checkpoint (`flownet_v4.4.pkl`, SHA-256 `a051572810b025c35013a35f044a08e6edb516ec1ffa1ac2878a48059f30d5fa`).
- **AirFrameXR** — MIT License, by jfbobier ([`jfbobier/AirFrameXR`](https://github.com/jfbobier/AirFrameXR)). The `AFXRIFE1` weight file format (layout 208), `export_rife44_weights.py`, pre-RIFE head-rotation alignment, full-resolution Catmull-Rom + still-gate synthesis shader design, and fixed-multiplier pacing + one-sample-in-hand pose stamping rules are adapted from AirFrameXR's MIT-licensed implementation.
