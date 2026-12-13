# LeafGuard AI — System Architecture

## Modular Monolith Overview

```
+-----------------------------------------------------------------------+
|  Clients: React/Vite UI  |  Client Python App  |  Recorded MP4 / Cam  |
+-----------------------------------------------------------------------+
               | (HTTP/JSON)            | (Python import)      |
               v                        v                      v
+---------------------------+   +---------------------------------------+
|  FastAPI Adapter          |   |  FrameSource Abstraction              |
|  (backend/app/main.py)    |   |  (Image, MP4, Webcam, Drona Adapter)  |
|  - /health/live & /ready  |   +---------------------------------------+
|  - X-Request-ID & Limits  |                      |
|  - Safe Image Decode      |                      v
+---------------------------+   +---------------------------------------+
               \                |  leafguard_sdk Core                   |
                +-------------> |  - Manifest & SHA-256 Verifier        |
                                |  - LeafGate + DiseaseHead (PyTorch /  |
                                |    ONNX Runtime)                      |
                                |  - OOD Prototype & Margin Gate        |
                                |  - Quality Gate (blur/luma/min-dim)   |
                                |  - Deterministic Knowledge Engine     |
                                +---------------------------------------+
                                                   |
                                                   v
                                +---------------------------------------+
                                |  Artifacts & Versioned Configs        |
                                |  - artifacts/manifest.json            |
                                |  - artifacts/leafguard_mv3small.pt    |
                                |  - configs/{labels,model_config,      |
                                |    thresholds,knowledge_base}.json    |
                                +---------------------------------------+
```

## Key Architectural Boundaries
1. **Single Shared Inference Core:** `leafguard_sdk` (and `ml/model.py` compatibility) is the sole owner of preprocessing, model loading, manifest verification, and calibrated gating. FastAPI and video replay both call it directly.
2. **Fail-Closed Artifact Loading:** Startup verifies `artifacts/manifest.json` (SHA-256, `model_version`, `num_disease_classes`, preprocessing policy) before accepting requests; `/health/ready` returns `503` if unverified.
3. **Hardware-Independent Drone Integration:** `FrameSource` decouples frame acquisition (timestamps, monotonic IDs, bounded queue, stale-frame dropping, reconnect backoff) from inference. No flight control or fabricated drone SDK calls exist.
4. **Offline-First & Zero-Spend:** All inference, knowledge lookup, and local SQLite inspection history run offline on CPU without external APIs.
