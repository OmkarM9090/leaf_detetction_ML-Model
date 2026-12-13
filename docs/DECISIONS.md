# LeafGuard AI — Architectural & Engineering Decisions

## ADR-001: Preserve Immutable 38-Class Baseline on `production-upgrade` Branch
- **Context:** Existing `artifacts/leafguard_mv3small.pt` (4,837,442 bytes, SHA-256 `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`) achieves 93.83% controlled macro F1 and 52.20% PlantDoc field macro F1.
- **Decision:** Work on `production-upgrade` git branch; never overwrite `artifacts/leafguard_mv3small.pt` unless a benchmarked candidate demonstrates measurable field improvement on identical overlapping splits.
- **Status:** Active.

## ADR-002: Modular Monolith + Reusable Python SDK (`leafguard_sdk`)
- **Context:** Client (Drona Aviation) needs programmatic Python inference for images, frames, batches, and recorded video without being coupled to FastAPI or React.
- **Decision:** Extract shared inference, manifest verification, video `FrameSource` replay, and deterministic agricultural knowledge engine into `leafguard_sdk/`, with FastAPI (`backend/app/`) as a thin HTTP adapter.
- **Status:** Implemented (`a3a87cb`).

## ADR-003: Cloud-First Heavy ML Training via Google Colab MCP
- **Context:** Owner laptop has 8 GB RAM and RTX 2050 4 GB VRAM; INR 0 budget.
- **Decision:** Keep local machine for code, tests, lightweight CPU inference, and video replay. Run heavy multi-candidate training/benchmarking in Google Colab Free T4 GPU (Kaggle Free as fallback).
- **Status:** Active (`Tesla T4 14.56 GB` verified in Colab).

## ADR-004: Safe Model Serialization, Manifest Verification & ONNX Parity
- **Context:** `safetensors` 0.8.0 C-extension segfaulted on Windows Python 3.15; PyTorch `weights_only=True` `.pt` works reliably and ONNX Runtime on Linux x86_64 achieved 3.44x CPU speedup (`3.90 ms` vs `13.40 ms`) with `6.44e-06` max logit diff.
- **Decision:** Maintain `artifacts/manifest.json` with expected SHA-256, model version, preprocessing, label count, and thresholds; fail closed on mismatch. Export final selected Phase 3 model to single-file ONNX (`dynamo=False, opset_version=18`) and verify parity.
- **Status:** Active.

## ADR-005: Reject PlantVillage-Only DINOv2-Small for Field Production
- **Context:** Benchmarked `rodynaemad/plant-disease-dinov2-small` (`88.4 MB`, `CC-BY-SA-4.0`) on Colab T4: `99.39%` macro F1 on PlantVillage controlled test, but collapsed to **`30.06%` macro F1** (`38.91%` e2e acc) on PlantDoc field test (`54.96 ms` GPU), plus ShareAlike license and no leaf gate.
- **Decision:** Prioritize field-balanced `EfficientNet-B0` (`72.21%` field sel macro F1, `80.0%` sel acc, BSD-3-Clause) and `MobileNetV3-Small/Large` with field-aware calibration rather than deploying `dinov2-small`.
- **Status:** Active (pending Phase 3 final calibration & selection).
