# dronn_rt_control

**Real-time-oriented periodic control architecture on Linux** (not hard real-time).

Independent C++17 service: fixed-rate control loop, UDP command ingress, flight state machine, watchdog, and a simulator flight backend.

## Build

```bash
bash ../scripts/build_rt_control.sh
# or:
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
./build/dronn_rt_tests
```

Requires POSIX UDP (`Linux`, `WSL`, or similar).

## Run

From repo root (reads `config.yaml`):

```bash
python scripts/start_rt_service.py
```

Or manually:

```bash
./build/dronn_rt_service --port 9999 --hz 20 --watchdog-hover 500 --watchdog-safe 2000
```

**Execution results:** Python waits for a correlated result for `Connect`, `Takeoff`, `Land`, and `Disconnect`. The service replies after backend execution, or reports an FSM rejection / backend failure.

Python (with `drone.enabled: true`, `drone.backend: rt_cpp`, `rt_control.enabled: true`):

```bash
python ../scripts/rt_cpp_ipc_demo.py
```

## Architecture

- **Thread A:** UDP receiver (blocking I/O, parsing, validation).
- **Thread B:** periodic control loop (`sleep_until`, default 20 Hz).
- **Buffer:** motion uses a latest-command slot; **critical** commands (`CONNECT`, `DISCONNECT`, `TAKEOFF`, `LAND`) use a separate slot so rapid RC cannot overwrite an pending land.

The control loop never waits on the network. Parsing and stale/sequence checks run in the receiver thread.

**Watchdog:** `Hover` sends zero RC after `watchdog_hover_ms` without a valid packet. `Safe` calls `emergency_stop()` then attempts `land()`; FSM updates only if the backend reports success. See [`../docs/SAFETY.md`](../docs/SAFETY.md).

**FSM:** `READY` is entered only after `backend->connect()` succeeds. Takeoff is allowed only from `READY` (grounded).

**Connect result:** success is sent only after the simulator backend connects successfully (not on UDP receive alone).

## Command packet (v1, 24 bytes, little-endian)

| Field | Type | Notes |
|-------|------|--------|
| version | u8 | `1` |
| command | u8 | see `command.hpp` |
| reserved | u16 | `0` |
| sequence | u32 | strictly increasing |
| timestamp_us | u64 | Python `time.time()` µs |
| lr, fb, ud, yaw | i16 each | clamped to ±100 in C++ |

### Execution result (8 bytes, little-endian)

| Field | Type | Notes |
|-------|------|-------|
| marker | u8 | `0xAC` |
| version | u8 | `1` |
| command | u8 | Original command |
| result | u8 | `0` success, `1` FSM rejection, `2` backend failure |
| sequence | u32 | Original command sequence |

Replies go to the sender captured with the original command, even if another
packet arrives before execution. Python validates the sender, version, command,
and sequence. Motion packets remain fire-and-forget.

`rt_control.command_timeout_sec` defaults to 1.5 s. A missing result raises an
error: it means execution is **unknown**, not that the command failed. Takeoff is
not automatically replayed. The controller conservatively treats an unknown
takeoff/landing outcome as airborne until a subsequent landing succeeds.
There is no continuous flight-state feedback from C++ (including watchdog lands).

Rebuild/restart the service together with the Python client: the new client
requires the 8-byte result and will time out against an older service that only
returns a one-byte Connect ACK.

## Automated validation

`python -m unittest discover -s tests -v` checks Python safety and result handling.
Build the service in `rt_control/build` first to include the loopback UDP integration
tests; these tests never connect to a physical drone.

GitHub Actions runs C++ and Python tests with both Debug and Release builds.
The C++ test translation unit explicitly keeps assertions enabled under `NDEBUG`
and checks that they are active before running its cases.

## Metrics

Every ~5 s the service prints loop period, execution time, jitter, deadline misses, RX/reject counts, watchdog activations, and estimated command-to-control latency (from Python timestamp).

Linux userspace scheduling does **not** guarantee hard real-time deadlines.

## Roadmap (not in this demo slice)

- `TelloUdpBackend` in-process (optional; Python `tello` backend remains)
- ARM64 cross-compile toolchain file
