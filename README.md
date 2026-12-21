# PatchLens — Zero-Shot Visual Anomaly Inspector

A modern, self-supervised Computer Vision inspection studio powered by **DINOv2 (`vit_small_patch14_dinov2.lvd142m`)** and a **PatchCore-inspired k-NN memory bank**.

Upload just **1–5 normal ("good") reference images** of any object—or launch one of 4 built-in industrial demo suites—and PatchLens detects scratches, missing components, cracks, stains, tears, and contamination with **zero retraining**.

## Unique Features
- **Zero-Shot / Few-Shot Detection:** No dataset labeling or GPU fine-tuning required.
- **Multi-Layer DINOv2 Patch Fusion:** Fuses intermediate ViT blocks (`5, 8, 11`) to capture both fine surface texture and high-level semantics.
- **Patch-to-Patch X-Ray Explainability:** Hover over any pixel of the query image to see its exact anomaly distance and a live zoomed comparison against its closest matching normal patch in the reference gallery.
- **DINOv2 PCA Semantic Visualization:** Inspect DINOv2's emergent self-supervised feature space mapped to RGB.
- **PatchCore Coreset Compression:** Toggle greedy farthest-point coreset compression (`100% / 50% / 25%`) and `k`-NN (`1 / 3 / 5`).
- **Leave-One-Out Auto-Calibration:** Automatically estimates normal patch baseline (`mean`, `p99`) and recommends a threshold when ≥ 2 reference images are enrolled.
- **Live 60 FPS Inspection Studio:** Switch between **Heatmap Overlay**, **Before / After Swipe Curtain**, **Mask + Boxes**, **DINOv2 PCA**, and **Original**—with live threshold slider, colormaps (`Turbo`, `Inferno`, `Viridis`, `Crimson`), webcam capture, and PNG/JSON report export.

## Built-in Industrial Demo Suites
1. **PCB Circuit Board** — Missing IC, copper trace scratch, thermal burn, solder bridge
2. **Woven Textile** — Torn weave, oil stain, foreign yellow fiber
3. **Precision Bearing** — Edge chip, corrosion spot, hairline crack
4. **Pill Blister Pack** — Missing capsule, wrong-color contamination, cracked shell

## Quick Start (Windows)
Double-click `run.bat`, or run:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8050
```
Then open **http://localhost:8050**.

> **Note:** On the very first inspection, `timm` downloads DINOv2 ViT-S/14 weights (~85 MB) once and caches them locally.
