---
title: FakeSV Without Neural Nets
emoji: 🎬
colorFrom: yellow
colorTo: blue
sdk: static
app_file: index.html
short_description: Can 96 lines of Python detect fake short videos?
tags:
  - fake-news
  - misinformation
  - short-video
  - fakesv
  - zero-neural-net
  - interpretable-ml
---

# FakeSV Without Neural Nets — Browser Demo

**Can 96 Lines of Python Detect Fake Short Videos?**

This static Space runs the exact mathematical pipeline of `detector.py` (96 lines, 4.3 KB, zero neural networks, zero external weight files) **100% locally in your browser**.

- **Zero downloads:** No Pyodide or model checkpoint download required.
- **Privacy preserving:** Uploaded videos stay on your device; frames are sampled locally via HTML5 `<video>` + `<canvas>` and scored with a native Jacobi eigensolver on the frame Gram matrix.
- **Interactive controls:** Switch between *Formula-Lite v2* and *Pure Math Formula*, edit Title / Screen OCR live, inspect the 8 formula terms + sampled frames + spectrum, and drag the **Residual Limit (`0.00`–`0.10`)** slider to observe how the bounded ridge residual resolves gray-zone `[0.40, 0.60]` cases without flipping high-confidence predictions.
