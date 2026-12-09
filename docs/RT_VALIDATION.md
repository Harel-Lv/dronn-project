# Validating `rt_control` (Phase B)

Requires **Linux or WSL** (POSIX UDP). Native Windows builds are not supported for the service.

```bash
cd rt_control
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/dronn_rt_tests
```

From repo root:

```bash
bash scripts/build_rt_control.sh
python scripts/rt_cpp_ipc_demo.py   # service must be running
```

Run the same checks with `-DCMAKE_BUILD_TYPE=Debug` as well as `Release`.
The test translation unit keeps assertions active in both configurations.

For hardware-free Python safety and actual Python-to-C++ UDP tests:

```bash
python -m pip install numpy 'opencv-python-headless>=4.8,<5' pyyaml
python -m unittest discover -s tests -v
```

Use headless OpenCV in the CI/test environment only; the interactive app still
requires `opencv-python` for its windows. Build the service first; integration
tests explicitly skip when `rt_control/build/dronn_rt_service` is absent.

The integration suite covers execution results, rejected commands, a deliberately
lost takeoff result, landing recovery, and reply routing to the original sender.
GitHub Actions runs these checks on Linux with both C++ configurations.
Physical Tello flight and interactive GUI behavior require separate validation.
