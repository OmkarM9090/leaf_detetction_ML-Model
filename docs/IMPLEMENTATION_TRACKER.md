# LeafGuard AI — Production Upgrade Implementation Tracker

**Branch:** `production-upgrade` (base commit `e38bb90`)  
**Baseline Artifact:** `artifacts/leafguard_mv3small.pt` (4,837,442 bytes, SHA-256 `db5aa34cd610d7fe1af6e3219450e5d52174bfc52e9c2d041f4536ac424ee1c2`)

| Task ID | Phase | Task Description | Dependencies | Acceptance Criteria | Status | Evidence / Notes |
|---|---|---|---|---|---|---|
| P0-01 | Phase 0 | Inspect repo, production PRD/GOAL, skills, git status, hardware, baseline reports, and Colab MCP | None | All docs read, `production-upgrade` branch created, 12/12 baseline tests pass, Colab MCP smoke test executed | `COMPLETED` | Colab MCP connected (`dae48597e115`, Linux, 12.67 GB RAM, 107.62 GB disk, CPU runtime); local RTX 2050 4096 MB VRAM |
| P0-02 | Phase 0 | Create persistent memory docs (`IMPLEMENTATION_TRACKER.md`, `DECISIONS.md`, `BLOCKERS.md`) | P0-01 | All tracker docs created and up to date | `COMPLETED` | Created in `docs/` |
| P1-01 | Phase 1 | Deep codebase & security audit -> `docs/PRODUCTION_AUDIT.md`, `docs/PRODUCTION_PLAN.md`, `docs/ARCHITECTURE.md` | P0-02 | Findings classified (confirmed defects, risks, improvements) with file/line evidence | `COMPLETED` | Created audit, plan, and architecture docs |
| P1-02 | Phase 1 | Fix critical reliability & security defects (manifest SHA-256 verification, fail-closed model load, bounded async decode/inference, request IDs, animated/pixel limits, structured logging) + regression tests | P1-01 | All P1 defects fixed, real-artifact regression tests pass | `COMPLETED` | 16/16 pytest passed (`10.98s`) |
| P2-01 | Phase 2 | Cloud training workflow, dataset provenance/license audit, OOD & field dataset curation | P1-02 | Provenance/license doc, reusable cloud CLI/notebook, diverse OOD set | `IN_PROGRESS` | Starting now |
| P3-01 | Phase 3 | Remote Colab GPU candidate benchmarking & calibration (requires Colab T4 GPU) | P2-01 | Candidate comparison on identical overlapping splits; promote only if improved | `BLOCKED` | Colab currently on CPU runtime; user needs `Runtime -> Change runtime type -> T4 GPU` |
| P4-01 | Phase 4 | Reusable Python SDK (`leafguard/`), `FrameSource` abstraction, recorded MP4/webcam replay, Drona adapter contract | P1-02 | SDK + video replay + bounded queue/timestamps/quality gate + unit/integration tests pass | `NOT_STARTED` | — |
| P5-01 | Phase 5 | Deterministic verified agricultural knowledge engine + modular frontend upgrade (video/webcam/advisory/history/export) | P4-01 | Source-linked KB (no fabricated dosages), modular UI, strict TS + Vite build pass | `NOT_STARTED` | — |
| P6-01 | Phase 6 | ONNX export & parity benchmark, security/lint/type checks, Docker, CI workflow, lightweight packaging | P5-01 | ONNX parity verified, Ruff/mypy/pytest/ESLint/Docker/CI pass | `NOT_STARTED` | — |
| P7-01 | Phase 7 | Final regression testing, client handover docs, rollback guide, client discovery checklist | P6-01 | All handover docs complete, final regression suite passes | `NOT_STARTED` | — |
