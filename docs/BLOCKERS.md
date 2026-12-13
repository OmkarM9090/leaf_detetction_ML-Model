# LeafGuard AI — Active Blockers & Manual Actions Required

| Blocker ID | Phase | Description | Impact | Required User Action / Workaround | Status |
|---|---|---|---|---|---|
| BLK-001 | Phase 3 | Google Colab MCP runtime is currently attached to a **CPU** runtime (`CUDA available: False`, Python 3.13.18, 12.67 GB RAM). | Remote GPU benchmarking & training (Phase 3) cannot run on GPU until switched to T4 GPU. | In the open Google Colab browser tab: click **Runtime -> Change runtime type -> T4 GPU -> Save**. Meanwhile, Phases 1, 2 (prep/scripts), 4, 5, 6 local software engineering tasks proceed unblocked. | `OPEN` |
| BLK-002 | Phase 4 / P2 | Drona Aviation exact drone camera hardware, firmware, video protocol (RTSP/UDP/ROS2), working altitude, and target crops are not confirmed yet. | Live physical drone camera stream cannot be tested. | Built hardware-independent `FrameSource` abstraction + MP4/webcam replay + documented adapter contract (`docs/DRONE_INTEGRATION.md`); physical integration deferred to client discovery (P2). | `OPEN (Expected P2)` |
