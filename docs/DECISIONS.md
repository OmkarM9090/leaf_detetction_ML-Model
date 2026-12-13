# LeafGuard AI — Architectural & Engineering Decisions

## ADR-001: Preserve Immutable 38-Class Baseline on `production-upgrade` Branch
- **Context:** Existing `artifacts/leafguard_mv3small.pt` (4,837,442 bytes, SHA-256 `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`) achieves 93.83% controlled macro F1 and 52.20% PlantDoc field macro F1.
- **Decision:** Work on `production-upgrade` git branch; never overwrite `artifacts/leafguard_mv3small.pt` unless a benchmarked candidate demonstrates measurable field improvement on identical overlapping splits.
- **Status:** Active.

## ADR-002: Modular Monolith + Reusable Python SDK (`leafguard_sdk`)
- **Context:** Client (Drona Aviation) needs programmatic Python inference for images, frames, batches, and recorded video without being coupled to FastAPI or React.
- **Decision:** Extract shared inference, manifest verification, video `FrameSource` replay, and deterministic agricultural knowledge engine into a clean Python package (`leafguard_sdk/`), with FastAPI (`backend/app/`) as a thin HTTP adapter over it.
- **Status:** Planned (Phase 1/4).

## ADR-003: Cloud-First Heavy ML Training via Google Colab MCP
- **Context:** Owner laptop has 8 GB RAM and RTX 2050 4 GB VRAM; INR 0 budget.
- **Decision:** Keep local machine for code, tests, lightweight CPU inference, video replay, and ONNX export. Run heavy multi-candidate training/benchmarking in Google Colab Free GPU (Kaggle Free as fallback).
- **Status:** Active (Colab MCP verified; awaiting user switch from CPU to T4 GPU for Phase 3).

## ADR-004: Safe Model Serialization & Manifest Verification
- **Context:** `safetensors` 0.8.0 C-extension segfaulted on Windows Python 3.15; PyTorch `weights_only=True` `.pt` works reliably and ONNX Runtime provides portable CPU deployment.
- **Decision:** Maintain `artifacts/manifest.json` with expected SHA-256, model version, preprocessing, label count, and thresholds; fail closed on mismatch. Support both `weights_only=True` `.pt` and verified ONNX Runtime inference.
- **Status:** Planned (Phase 1/6).
