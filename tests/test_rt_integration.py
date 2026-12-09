"""Python-to-C++ tests over real loopback UDP, using only the simulator."""
import os
from pathlib import Path
import socket
import struct
import subprocess
import time
import unittest

from app.drone.drone_controller import DroneController
from app.drone.rt_cpp_client import RtCommandRejected, RtCommandTimeout, RtCppClient


SERVICE = Path(__file__).resolve().parents[1] / "rt_control" / "build" / "dronn_rt_service"


class DropTakeoffResult:
    """Lose a result after execution, without changing the sent command."""

    def __init__(self, sock):
        self.sock = sock

    def __getattr__(self, name):
        return getattr(self.sock, name)

    def recv(self, size):
        while True:
            data = self.sock.recv(size)
            if len(data) == 8 and data[2] == 1:
                continue
            return data


@unittest.skipUnless(os.name != "nt" and SERVICE.is_file(), "build the POSIX C++ service first")
class ServiceTests(unittest.TestCase):
    def setUp(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        self.proc = subprocess.Popen(
            [str(SERVICE), "--bind", "127.0.0.1", "--port", str(port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self.stop_service)
        self.client = RtCppClient({"rt_control": {"port": port, "command_timeout_sec": 0.2}})
        deadline = time.monotonic() + 3
        while True:
            try:
                self.client.connect()
                break
            except (OSError, RtCommandTimeout):
                if self.proc.poll() is not None or time.monotonic() > deadline:
                    raise
                time.sleep(0.02)
        self.addCleanup(self.client.close)

    def stop_service(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=3)

    def test_execution_results_and_rejected_duplicate_takeoff(self):
        self.client.takeoff()
        self.client.send_rc(0, 30, 0, 0)
        with self.assertRaises(RtCommandRejected):
            self.client.takeoff()
        self.client.land()
        self.client.land()  # already-grounded landing is idempotent
        self.client.takeoff()  # proves landing really returned the FSM to READY
        self.client.land()

    def test_lost_takeoff_result_keeps_controller_ready_to_land(self):
        drone = DroneController({"drone": {"enabled": True, "backend": "rt_cpp"}})
        drone._rt_client = self.client
        original = self.client._sock
        self.client._sock = DropTakeoffResult(original)
        try:
            with self.assertRaises(RtCommandTimeout):
                drone.takeoff()
        finally:
            self.client._sock = original
        self.assertTrue(drone.is_airborne)
        with self.assertRaises(RtCommandRejected):
            self.client.takeoff()  # the original command executed despite the lost result
        drone.land()
        self.assertFalse(drone.is_airborne)
        self.client.takeoff()
        self.client.land()

    def test_result_destination_is_captured_with_each_command(self):
        # A second sender may arrive before the control loop executes LAND.
        # Its RC packet must not redirect LAND's result away from this client.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
            self.client.takeoff()
            self.client._send_named("land")
            seq = self.client._sequence
            other.sendto(
                struct.pack("<BBHIQhhhh", 1, 12, 0, seq + 1, int(time.time() * 1e6), 0, 0, 0, 0),
                ("127.0.0.1", self.client._port),
            )
            self.client._sock.settimeout(1)
            data = self.client._sock.recv(256)
            self.assertEqual(struct.unpack("<BBBBI", data), (0xAC, 1, 2, 0, seq))
            # The receiver currently shares sequence state across senders.
            self.client._sequence = seq + 1
            self.client._sock.settimeout(None)

    def test_watchdog_lands_again_after_another_takeoff(self):
        self.client.takeoff()
        for flight in (1, 2):
            with self.subTest(flight=flight):
                # A new takeoff is accepted only after the watchdog has landed
                # and returned the real C++ FSM to READY. Rejected takeoffs do
                # not feed the watchdog, so both timeouts still occur.
                deadline = time.monotonic() + 5
                while True:
                    try:
                        self.client.takeoff()
                        break
                    except RtCommandRejected:
                        if time.monotonic() >= deadline:
                            self.fail(f"watchdog did not land flight {flight}")
                        time.sleep(0.05)
        self.client.land()


if __name__ == "__main__":
    unittest.main()
