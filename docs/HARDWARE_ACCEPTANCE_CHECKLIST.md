# LeafGuard AI — Physical Pluto Camera Acceptance Checklist

**Status:** `HARDWARE_VERIFICATION_PENDING`  
**Target Hardware:** Drona Aviation Pluto X / Pluto 1.2 Wi-Fi Camera Module (`PlutoCam`)

## Safety Prerequisites (Mandatory Before Testing)
- [ ] Place the Pluto drone on a **flat, stationary, non-conducting surface** indoors or in a controlled classroom area.
- [ ] Keep propellers **disarmed** during initial camera stream and ML verification (no flight control software runs in LeafGuard AI).
- [ ] Confirm battery voltage is healthy (`>= 3.4V` per `Manual/PlutoCam.pdf`).

## Software & Link Checks
- [ ] `ffmpeg -version` succeeds from terminal.
- [ ] `plutocam` (`>= 0.5.0`) installed in Python environment (`pip show plutocam`).
- [ ] PC connected to Pluto camera Wi-Fi hotspot.
- [ ] Official upstream smoke test displays live video:
  `plutocam stream start --out-file - | ffplay -i -fflags nobuffer -flags low_delay -probesize 32 -sync ext -`

## LeafGuard AI Integration Acceptance
- [ ] Run `python examples/pluto_demo.py --width 1280 --height 720 --interval 0.5 --detect`
- [ ] Confirm HUD shows `Link: CONNECTED` and live FPS > 5 FPS without freeze or memory growth over 2 minutes.
- [ ] Hold a **healthy leaf** in front of the Pluto camera -> confirms `LEAF_DETECTED` + `HEALTHY`.
- [ ] Hold a **diseased leaf** (or printed/real specimen) -> confirms `LEAF_DETECTED` + `UNHEALTHY` (and supported class if within 38 classes).
- [ ] Hold a **non-leaf object** (phone/hand/desk) -> confirms `NON_LEAF`.
- [ ] Press **`C`** -> confirm raw frame + JSON metadata saved cleanly under `captures/`.
- [ ] Disconnect camera Wi-Fi briefly -> confirm bounded reconnect message and clean exit without hung `ffmpeg`/`plutocam` processes.
- [ ] Press **`Q`** or **`ESC`** -> confirm immediate window close and zero background processes.
