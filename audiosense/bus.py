"""Localhost messaging between the hub and the workers (ZeroMQ, in both environments).

hub -> workers  PUB/SUB    audio blocks and control messages
workers -> hub  PUSH/PULL  results and status, as JSON
"""
from __future__ import annotations

import json
import threading

import numpy as np
import zmq

AUDIO, CONTROL = b"a", b"c"
HOST = "tcp://127.0.0.1"


class HubBus:
    def __init__(self):
        ctx = zmq.Context.instance()
        self._pub, self.pull = ctx.socket(zmq.PUB), ctx.socket(zmq.PULL)
        self._pub.set_hwm(0)  # never drop audio silently; analyzers drop bins visibly instead
        self.pull.set_hwm(0)
        self.pub_port = self._pub.bind_to_random_port(HOST)
        self.pull_port = self.pull.bind_to_random_port(HOST)
        self._lock = threading.Lock()  # sockets are not thread safe

    def send_audio(self, start: int, pcm: np.ndarray) -> None:
        with self._lock:
            self._pub.send_multipart([AUDIO, str(start).encode(), pcm.astype(np.float32).tobytes()])

    def send_control(self, **message) -> None:
        with self._lock:
            self._pub.send_multipart([CONTROL, json.dumps(message).encode()])

    def receive(self, timeout_ms: int) -> dict | None:
        return json.loads(self.pull.recv()) if self.pull.poll(timeout_ms) else None


class WorkerBus:
    def __init__(self, pub_port: int, pull_port: int):
        ctx = zmq.Context.instance()
        self.sub, self._push = ctx.socket(zmq.SUB), ctx.socket(zmq.PUSH)
        self.sub.set_hwm(0)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub.connect(f"{HOST}:{pub_port}")
        self._push.setsockopt(zmq.LINGER, 1000)
        self._push.connect(f"{HOST}:{pull_port}")
        self._lock = threading.Lock()

    def send(self, **message) -> None:
        with self._lock:
            self._push.send(json.dumps(message).encode())

    def receive(self, timeout_ms: int):
        """Returns ("audio", start_sample, pcm), ("control", dict) or None."""
        if not self.sub.poll(timeout_ms):
            return None
        parts = self.sub.recv_multipart()
        if parts[0] == AUDIO:
            return "audio", int(parts[1]), np.frombuffer(parts[2], dtype=np.float32)
        return "control", json.loads(parts[1])
