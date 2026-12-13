# LeafGuard AI — Production Repository Audit

**Audit Date:** 2026-12-14  
**Reviewed Branch / Commit:** `production-upgrade` (base `e38bb90`)  
**Audited Baseline Artifact:** `artifacts/leafguard_mv3small.pt` (4,837,442 bytes, SHA-256 `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`)

---

## 1. Baseline Verification Summary

Verified against `reports/data_cleaning_report.json`, `reports/training_report.json`, `reports/evaluation_report.json`, and `pytest -v tests/`:
- **Clean dataset:** 11,457 samples (`train=8,109`, `val=1,344`, `cal=892`, `test_controlled=888`, `test_field=222`, `cal_ood=1`, `test_ood=1`).
- **Controlled test (`test_controlled`, n=888):** Leaf recall `99.86%`, strict negative rejection `100.0%`, hard negative rejection `100.0%`, selective disease macro-F1 `93.83%` (coverage `94.26%`, end-to-end accuracy `88.94%`).
- **PlantDoc field test (`test_field`, n=222):** Leaf recall `98.65%`, selective disease macro-F1 `52.20%`, coverage `45.05%`, end-to-end accuracy `28.83%`.
- **CPU latency:** `p50 = 12.09 ms`, `p95 = 15.12 ms`.
- **Automated tests:** `12/12` passed (`9.57s`).

---

## 2. Findings Classification

### A. Confirmed Defects (Must Fix in Phase 1 / Phase 2)

| ID | Area | Severity | Evidence & Root Cause | Remediation |
|---|---|---|---|---|
| AUD-01 | Artifact Integrity & Compatibility | **Critical** | `ml/model.py:load_inference_bundle()` loads `leafguard_mv3small.pt` without verifying expected SHA-256, `model_version`, `num_disease_classes`, or `labels.json` schema against a signed/trusted manifest. | Add `artifacts/manifest.json` with SHA-256, version, class count, preprocessing hash; fail closed on mismatch. |
| AUD-02 | API Reliability & Resource Safety | **High** | `backend/app/main.py:predict()` does not check `Content-Length` before reading, does not `await image.close()` in `finally:`, does not reject animated WebP/multi-frame or `<16px` degenerate images, and runs inference synchronously on the `async def` event loop. | Add `Content-Length` pre-check, `finally: await image.close()`, animated/min-dim checks, `X-Request-ID`, and bounded thread/timeout execution. |
| AUD-03 | Readiness & Error Sanitization | **High** | `backend/app/main.py:/health` exposes raw `"error": state.load_error` in public JSON and returns HTTP `200` even when `status == "degraded"`. | Add `/health/live` (200) and `/health/ready` (503 when model unavailable); sanitize public error messages; log details internally. |
| AUD-04 | OOD Evaluation Sample Deficit | **Critical** | `reports/data_cleaning_report.json` has `cal_ood: 1` and `test_ood: 1` because all 38 PlantVillage classes were promoted to supported. OOD false-acceptance cannot be measured on 1 sample. | Build dedicated multi-hundred-sample OOD calibration and test sets from non-PlantVillage species/stresses/negatives. |
| AUD-05 | Field Disease Accuracy Gap | **Critical** | PlantDoc field selective macro-F1 is `52.20%` (`28.83%` e2e). Driven by PlantVillage studio domain dominance and conservative `max_ood_distance=0.30`. | Benchmark field-balanced training, MobileNetV3-Large / EfficientNet-B0, and disease-trained checkpoints in Colab GPU. |
| AUD-06 | Duplicate Clustering Transitivity | **Medium** | `ml/prepare_data.py` assigns `group_id` on first `dHash <= 4` match instead of Union-Find connected components, risking split leakage across transitive near-duplicates (A~B~C). | Replace linear first-match grouping with Union-Find connected components on `dHash <= 4`. |
| AUD-07 | Unconditional Full-Dataset RAM Preload | **Medium** | `ml/train.py` preloads all 9,453 `train+val` images (~1.8 GB `uint8`) into RAM on CUDA, which violates 8 GB laptop memory safety on larger datasets. | Make disk-backed lazy loading the default, with optional bounded `--preload-max-mb` and full checkpoint/resume state. |

### B. Potential Risks

| ID | Area | Risk Description | Mitigation |
|---|---|---|---|
| RSK-01 | Commercial Licensing | PlantVillage (CC0/public) vs PlantDoc (CC BY 4.0) vs COCO (CC BY 4.0 / Flickr image-specific terms) vs candidate HuggingFace checkpoints & Ultralytics (AGPL-3.0) have mixed commercial terms. | Audit and segregate research-only vs commercial-eligible datasets/detectors in `docs/DATASET_PROVENANCE.md` and `MODEL_CARD.md`. |
| RSK-02 | Python 3.15 + Torch Worker Thread Crash | `torchvision.transforms.functional.to_tensor` and `DataLoader(num_workers>0)` crashed on Windows Python 3.15 (`access violation` / worker exit). | Use `np.asarray(..., dtype=np.float32)` tensor conversion and test bounded concurrency safely; target Python 3.11/3.12 in Docker/CI. |
| RSK-03 | Frontend Request Races & Monolith | `frontend/src/App.tsx` (492 lines) lacks `AbortController` request cancellation/timeouts and mixes screening, scope, and evaluation views. | Split into modular components and add `AbortController` + explicit timeout/error states. |

### C. Improvement Opportunities

| ID | Area | Opportunity |
|---|---|---|
| IMP-01 | Reusable SDK & Video | Extract `leafguard_sdk` (image, frame, batch, `FrameSource` for MP4/webcam/future Drona adapter) independent of FastAPI. |
| IMP-02 | Agricultural Knowledge | Add deterministic, versioned, source-linked IPM/prevention KB (`configs/knowledge_base.json`) with ICAR/APEDA citations. |
| IMP-03 | ONNX Deployment | Export validated PyTorch model to ONNX and benchmark numerical parity + CPU latency vs PyTorch. |
