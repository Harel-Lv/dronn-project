# Safety model (dronn-project)

This is a **hobby / learning project**, not a certified or commercial drone product.  
Operators are responsible for safe flight, local laws, and keeping people clear of the aircraft.

## Two control paths

| Path | When used | Notes |
|------|-----------|--------|
| **Python + Tello** (`drone.backend: tello`) | Real DJI Tello flights | Primary production path. Uses `djitellopy` (UDP SDK), not the 24-byte `rt_control` packet. |
| **Python + rt_cpp** | Demo / architecture study | UDP to `dronn_rt_service` → **simulator backend only** today. Not validated on physical hardware. |

Computer vision (gestures, tracking, chase) runs in Python. Safety logic differs slightly per path but shares ideas: clamp RC, hover on timeout, block motion when inappropriate.

## Python (`DroneController`)

- **Keepalive:** periodic `send_rc(0,0,0,0)` while airborne so Tello does not auto-land after ~15 s silence.
- **Emergency land:** **L** in gesture/manual/tracking/chase modes.
- Emergency-key handlers ask `DroneController.land()` even when the local airborne flag is false; the controller resolves the real Tello height or C++ service state. This also applies during body-follow calibration.
- **Quit:** **Esc** always exits; **q** blocked while airborne.
- **Telemetry HUD:** link lost, battery warn, low-battery auto-land (config thresholds), motor temperature.
- **Critical-battery retries:** an unconfirmed landing is retried after `drone.battery_land_retry_seconds` (default 2 s, minimum 0.5 s). A failed zero-RC send does not suppress the land attempt. Retries pause during telemetry loss and stop after landing succeeds.
- **FPV:** stale/frozen stream treated as no frame; manual keyboard still flies without video; FPV decoder can reopen after `djitellopy` read errors.
- **Takeoff / land:** resync with Tello height when SDK replies are lost; refusal when battery/temp blocks takeoff.
- **Failed land:** positive or unknown height preserves a potentially-airborne state and propagates the SDK error. An uncertain local flag alone never counts as proof of landing; session cleanup also checks the real drone when that flag is stale.
- **RT command results:** takeoff/land wait for a matching execution result. A timeout leaves flight state uncertain and is conservatively treated as airborne until a landing succeeds. No automatic takeoff retry.
- **Gestures:** intent stabilizer (extra frames for TAKEOFF/LAND); enrolled-face gate in `webcam_faces`.
- **Manual keys:** `pynput` is global; RC only when the session OpenCV window is focused.
- **Body-follow identity:** with `tracking.require_identity_profile: true`, automatic RC requires a matching enrolled face throughout tracking, including after reuse of body calibration. Missing profiles/models, verification errors, and non-matches send zero RC and reset motion smoothing. InsightFace keeps its configured frame-skipping interval; the landmarks backend also enforces the gate. Emergency keys and telemetry continue while identity is blocked. Matching a face gates movement; it does not associate that face with a particular detected body in a multi-person scene.
- **Face-name prompts:** manual-mode N never opens terminal input while airborne. A live Tello must also report height 0 without telemetry loss; a positive/unknown height blocks the prompt. Land first, then press N to save a name.

## C++ (`rt_control`)

Real-time-**oriented** periodic loop (default 20 Hz) on Linux/WSL — **not** hard real-time.

- **Flight state machine:** motion only in `FLYING` / `HOVERING`; takeoff only from `READY` after backend connect; `READY` only after successful `backend->connect()`.
- **Command queue:** critical commands use a separate slot; pending **Land** / **Disconnect** are not replaced by **Takeoff** / **Connect**.
- **Watchdog:**
  - **Hover** — no valid command for `watchdog_hover_ms` → zero RC (simulated hover).
  - **Safe** — no command for `watchdog_safe_ms` → `emergency_stop()` then **controlled** `land()` if backend reports success; FSM reflects land failure if not.
  - Each successful takeoff re-arms watchdog landing, including a takeoff after an earlier watchdog-triggered landing.
- **UDP ingress:** version/size checks, RC clamp, stale/future timestamps (see `rt_control/README.md`).

Simulator success does **not** prove Tello behavior.

## What is not guaranteed

- No guarantee against Wi‑Fi dropouts, SDK bugs, or mis-detected gestures.
- No geofencing, obstacle avoidance, or redundant hardware failsafes.
- InsightFace / MediaPipe can misclassify; always supervise the drone.

## Recommended preflight

1. `python scripts/smoke_test.py`
2. For Tello: `python scripts/verify_tello.py` on `Tello-XXXXXX` Wi‑Fi only.
3. Open area, battery above config block threshold, motors cool.
4. Test **L** on the ground, then short hover before gesture/tracking.

## Reporting issues

Document: mode, config (`drone` section), terminal log, whether FPV was active, and if link/battery HUD showed warnings.
