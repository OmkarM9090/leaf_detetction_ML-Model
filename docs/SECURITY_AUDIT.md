# LeafGuard AI — Security Audit Report

**Review Date:** 2026-12-14  
**Scope:** `backend/app/main.py`, `ml/model.py`, `leafguard_sdk/`, `frontend/`, dependencies, and artifact loading.

## Verified Controls
1. **Model Artifact Integrity & Safe Loading (`ml/model.py`, `artifacts/manifest.json`):**
   - `torch.load(..., weights_only=True)` prevents arbitrary pickle code execution.
   - `load_inference_bundle()` verifies SHA-256, `model_version`, and `num_disease_classes` against `artifacts/manifest.json` and fails closed on mismatch (`tests/test_regression_security.py`).
2. **Upload & Resource Boundaries (`backend/app/main.py`):**
   - `Content-Length` pre-checked before reading multipart body (`413` on `> 10 MiB` image / `> 50 MiB` video).
   - Magic bytes checked (`JPEG`, `PNG`, `WebP`); `Image.MAX_IMAGE_PIXELS = 20_000_000` guards against decompression bombs.
   - Animated/multi-frame images (`is_animated` / `n_frames > 1`) and `<16px` degenerate images rejected (`400 INVALID_IMAGE`).
   - `UploadFile.close()` enforced in `finally:`; temporary video files deleted in `finally:`.
   - Bounded concurrent inference via `asyncio.Semaphore(MAX_CONCURRENT_INFERENCE)`.
3. **SSRF Protection (`leafguard_sdk/framesource.py`):**
   - `validate_network_camera_url()` restricts schemes to `rtsp`/`http`/`https`, blocks link-local (`169.254.0.0/16`) / multicast IPs, and requires an explicit host allowlist.
4. **Error Sanitization & Observability (`backend/app/main.py`):**
   - `/health` sanitizes internal errors (`"model_unavailable"`), `/health/ready` returns `503` when degraded, and `X-Request-ID` is attached to every response.
5. **CORS & Secrets:**
   - CORS restricted to explicit localhost origins by default (`allow_credentials=False`). No hardcoded secrets or tokens in source.

## Remaining Recommendations for Network-Exposed Deployments
- When deploying beyond localhost, enable TLS termination (reverse proxy), bearer/API-key authentication, and per-IP rate limiting.
- Run `pip-audit` and `npm audit` in CI (`.github/workflows/ci.yml`).
