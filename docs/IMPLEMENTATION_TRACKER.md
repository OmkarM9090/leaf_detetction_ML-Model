# LeafGuard AI — Production Upgrade Implementation Tracker

**Branch:** `production-upgrade` (base commit `e38bb90`)  
**Preserved Baseline Artifact:** `artifacts/leafguard_mv3small.pt` (4,837,442 bytes, SHA-256 `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`)

| Task ID | Phase | Task Description | Dependencies | Acceptance Criteria | Status | Evidence / Notes |
|---|---|---|---|---|---|---|
| P0-01 | Phase 0 | Inspect repo, production PRD/GOAL, skills, git status, hardware, baseline reports, and Colab MCP | None | All docs read, `production-upgrade` branch created, 12/12 baseline tests pass, Colab MCP smoke test executed | `COMPLETED` | Baseline verified |
| P0-02 | Phase 0 | Create persistent memory docs (`IMPLEMENTATION_TRACKER.md`, `DECISIONS.md`, `BLOCKERS.md`) | P0-01 | All tracker docs created | `COMPLETED` | Created in `docs/` |
| P1-01 | Phase 1 | Deep codebase & security audit -> `PRODUCTION_AUDIT.md`, `PRODUCTION_PLAN.md`, `ARCHITECTURE.md` | P0-02 | Findings classified with evidence | `COMPLETED` | Created in `docs/` |
| P1-02 | Phase 1 | Fix critical reliability & security defects + regression tests | P1-01 | Manifest SHA-256 verification, API hardening, Union-Find dedup, resume ckpts | `COMPLETED` | `16/16` pytest passed (`02c6e0e`) |
| P2-01 | Phase 2 | Cloud workflow, provenance/license audit, Indian crop taxonomy | P1-02 | Provenance doc, taxonomy, cloud benchmark script | `COMPLETED` | `docs/DATASET_PROVENANCE.md`, `ml/benchmark_candidates.py` |
| P3-01 | Phase 3 | Remote Colab T4 GPU benchmarking, OOD curation, field-calibrated training & artifact selection | P2-01 | Candidate comparison, OOD set (>100 samples), winning model promoted only if improved | `COMPLETED` | Colab T4 (`54e361b4f95e`) trained/evaluated `leafguard-effb0-v3.0.0` (`64.89%` field sel F1, `93.10%` health triage acc, `95.06%` Rice OOD rejection) + `leafguard_ssdlite_leaf.pt` (`87.95%` AP@0.5); promoted via `scripts/promote_v3.py` (`22/22` pytest passed) |
| P4-01 | Phase 4 | Reusable Python SDK (`leafguard_sdk/`), `FrameSource` MP4/webcam replay, Drona contract | P1-02 | SDK + video replay + tests pass; localization audit done | `COMPLETED` | `22/22` pytest passed; `SSDLite320` localization integrated in `ml/detector.py` & `backend/app/main.py` |
| P5-01 | Phase 5 | Deterministic agricultural KB + modular frontend upgrade | P4-01 | ICAR/APEDA KB, `AdvisoryPanel`, `VideoReplayPanel`, `HistoryPanel`, `npm run build` | `COMPLETED` | `npm run build` (`2.71s`), 2-level `Leaf health` triage UI, `22/22` pytest passed |
| P6-01 | Phase 6 | ONNX export & parity benchmark, security audit, Dockerfile, CI | P5-01 | ONNX parity verified, `Dockerfile`, CI, `SECURITY_AUDIT.md` | `COMPLETED` | `leafguard_effb0.onnx` parity verified on Colab (`2.2x` speedup, `6.20e-06` max diff, `100%` top-1 match); `Dockerfile`, CI, `SECURITY_AUDIT.md` |
| P7-01 | Phase 7 | Final regression testing, handover docs, rollback guide, release ZIPs | P6-01 | Final regression with promoted model & updated reports | `COMPLETED` | `22/22` pytest passed on `v3.0.0` artifacts; `MODEL_CARD.md`, `STATUS.md`, `DATASET_PROVENANCE.md` updated; `BLK-002` (Drona hardware P2) documented |
