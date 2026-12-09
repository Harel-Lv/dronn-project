"""Correlated results, malformed/stale replies, and explicit failures."""
import socket
import struct
import unittest
from unittest.mock import Mock, patch

from app.drone.rt_cpp_client import RtCommandRejected, RtCommandTimeout, RtCppClient


def result(command=1, status=0, sequence=1, marker=0xAC, version=1):
    return struct.pack("<BBBBI", marker, version, command, status, sequence)


class ClientTests(unittest.TestCase):
    def client(self, replies):
        client = RtCppClient({"rt_control": {"command_timeout_sec": 0.05}})
        client._sock = Mock()
        client._sock.recv.side_effect = replies
        return client

    def test_ignores_old_malformed_and_wrong_command_results(self):
        client = self.client([
            b"\xac", result(sequence=0), result(command=2),
            result(marker=0), result(version=9), result(),
        ])
        client.takeoff()
        self.assertEqual(client._sock.recv.call_count, 6)
        self.assertEqual(client._sock.sendto.call_count, 1)
        self.assertEqual(struct.unpack("<BBHIQhhhh", client._sock.sendto.call_args.args[0])[3], 1)
        client._sock.settimeout.assert_called_with(None)

    def test_rejected_command_raises(self):
        client = self.client([result(status=1)])
        with self.assertRaises(RtCommandRejected):
            client.takeoff()

    def test_backend_failure_raises(self):
        client = self.client([result(status=2)])
        with self.assertRaisesRegex(RuntimeError, "backend failed"):
            client.takeoff()

    def test_missing_result_raises_timeout_without_replaying_takeoff(self):
        client = self.client([socket.timeout()])
        with self.assertRaises(RtCommandTimeout):
            client.takeoff()
        self.assertEqual(client._sock.sendto.call_count, 1)
        client._sock.settimeout.assert_called_with(None)

    def test_continuous_invalid_results_cannot_extend_deadline(self):
        client = self.client([b"invalid"] * 10)
        with patch("app.drone.rt_cpp_client.time.monotonic", side_effect=[0, 0.01, 0.06]):
            with self.assertRaises(RtCommandTimeout):
                client.takeoff()

    def test_failed_connect_closes_socket(self):
        sock = Mock()
        sock.recv.side_effect = socket.timeout()
        with patch("app.drone.rt_cpp_client.socket.socket", return_value=sock):
            client = RtCppClient({})
            with self.assertRaises(RtCommandTimeout):
                client.connect()
        sock.close.assert_called_once()
        self.assertIsNone(client._sock)

    def test_close_always_releases_socket_but_reports_missing_result(self):
        client = self.client([socket.timeout()])
        sock = client._sock
        with self.assertRaises(RtCommandTimeout):
            client.close()
        sock.close.assert_called_once()
        self.assertIsNone(client._sock)

    def test_rc_remains_fire_and_forget(self):
        client = self.client([])
        client.send_rc(200, -200, 0, 0)
        client._sock.recv.assert_not_called()
        packet = struct.unpack("<BBHIQhhhh", client._sock.sendto.call_args.args[0])
        self.assertEqual(packet[-4:], (100, -100, 0, 0))


if __name__ == "__main__":
    unittest.main()
