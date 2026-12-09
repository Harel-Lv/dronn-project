"""UDP client for dronn_rt_service with correlated execution results."""
from __future__ import annotations

import socket
import struct
import threading
import time
from typing import Any

from app.drone.safety_rc import clamp_rc

_PROTOCOL_VERSION = 1
_CONNECT_ACK = 0xAC
_PACKET_FMT = "<BBH I Q hhhh"  # 24 bytes, little-endian
_PACKET_SIZE = struct.calcsize(_PACKET_FMT)
_RESULT_FMT = "<BBBBI"  # marker, version, command, result, sequence
_RESULT_SIZE = struct.calcsize(_RESULT_FMT)

_CMD = {
    "takeoff": 1,
    "land": 2,
    "hover": 3,
    "forward": 4,
    "back": 5,
    "left": 6,
    "right": 7,
    "up": 8,
    "down": 9,
    "rotate_cw": 10,
    "rotate_ccw": 11,
    "rc_direct": 12,
    "connect": 13,
    "disconnect": 14,
}


class RtCommandRejected(RuntimeError):
    """The service explicitly rejected the command before backend execution."""


class RtCommandTimeout(RuntimeError):
    """Execution is unknown: the command or its result may have been lost."""


class RtCppClient:
    def __init__(self, cfg: dict[str, Any]) -> None:
        rt = cfg.get("rt_control", {})
        self._host = str(rt.get("host", "127.0.0.1"))
        self._port = int(rt.get("port", 9999))
        self._command_timeout = max(0.05, float(rt.get("command_timeout_sec", 1.5)))
        self._sock: socket.socket | None = None
        self._sequence = 0
        self._lock = threading.RLock()

    def connect(self) -> None:
        with self._lock:
            if self._sock is not None:
                self._sock.close()
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                # A connected UDP socket also filters replies from other senders.
                self._sock.connect((self._host, self._port))
                self._request("connect")
            except Exception:
                self._sock.close()
                self._sock = None
                raise

    def close(self) -> None:
        with self._lock:
            if self._sock is not None:
                try:
                    self._request("disconnect")
                finally:
                    self._sock.close()
                    self._sock = None

    def takeoff(self) -> None:
        self._request("takeoff")

    def land(self) -> None:
        self._request("land")

    def send_rc(self, lr: int, fb: int, ud: int, yaw: int) -> None:
        lr, fb, ud, yaw = clamp_rc(lr, fb, ud, yaw)
        with self._lock:
            self._send("rc_direct", lr=lr, fb=fb, ud=ud, yaw=yaw)

    def _request(self, name: str) -> None:
        with self._lock:
            sequence = self._send_named(name)
            assert self._sock is not None
            deadline = time.monotonic() + self._command_timeout
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RtCommandTimeout(f"rt_cpp: {name} result timed out; execution unknown")
                    self._sock.settimeout(remaining)
                    try:
                        data = self._sock.recv(256)
                    except socket.timeout as exc:
                        raise RtCommandTimeout(
                            f"rt_cpp: {name} result timed out; execution unknown"
                        ) from exc
                    if len(data) != _RESULT_SIZE:
                        continue
                    marker, version, command, result, reply_sequence = struct.unpack(_RESULT_FMT, data)
                    if (marker, version, command, reply_sequence) != (
                        _CONNECT_ACK, _PROTOCOL_VERSION, _CMD[name], sequence
                    ):
                        continue
                    if result == 1:
                        raise RtCommandRejected(f"rt_cpp: service rejected {name}")
                    if result != 0:
                        raise RuntimeError(f"rt_cpp: {name} backend failed (result={result})")
                    return
            finally:
                self._sock.settimeout(None)

    def _send_named(self, name: str) -> int:
        return self._send(name, lr=0, fb=0, ud=0, yaw=0)

    def _send(
        self,
        name: str,
        *,
        lr: int = 0,
        fb: int = 0,
        ud: int = 0,
        yaw: int = 0,
    ) -> int:
        if self._sock is None:
            raise RuntimeError("RtCppClient not connected")
        cmd = _CMD.get(name)
        if cmd is None:
            raise ValueError(f"unknown rt command: {name!r}")
        self._sequence += 1
        ts_us = int(time.time() * 1_000_000)
        packet = struct.pack(
            _PACKET_FMT,
            _PROTOCOL_VERSION,
            cmd,
            0,
            self._sequence,
            ts_us,
            int(lr),
            int(fb),
            int(ud),
            int(yaw),
        )
        if len(packet) != _PACKET_SIZE:
            raise RuntimeError(f"packet size mismatch: {len(packet)}")
        self._sock.sendto(packet, (self._host, self._port))
        return self._sequence
