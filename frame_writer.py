"""
Fast PNG frame writer for recordings (stdlib only: zlib + struct).

ti.tools.imwrite took ~0.2 s per 1024x1024 frame, which made a 2-3 minute
recording (thousands of frames) take longer to encode than to simulate. This
writer uses zlib level 1 and encodes/writes on background threads (zlib releases
the GIL), so the simulation keeps stepping while frames are saved.

Images are 8-bit RGB PNGs, oriented like the window (Taichi's y axis points up).
"""

from __future__ import annotations

import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def encode_png(rgb: np.ndarray, level: int = 1) -> bytes:
    """rgb: (height, width, 3) uint8, rows top to bottom."""
    h, w, _ = rgb.shape
    raw = np.empty((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0                      # filter type 0 (none) per row
    raw[:, 1:] = rgb.reshape(h, w * 3)
    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(raw.tobytes(), level)) + _chunk(b"IEND", b""))


def taichi_rgb_to_image(arr: np.ndarray) -> np.ndarray:
    """Taichi display array [x][y][3] floats 0..1 (y up) -> (h, w, 3) uint8, rows top-down."""
    img = np.clip(arr, 0.0, 1.0)
    img = (img * 255.0 + 0.5).astype(np.uint8)
    return np.ascontiguousarray(img.transpose(1, 0, 2)[::-1])


class FrameWriter:
    """Encode and write frames on worker threads, with bounded backlog."""

    def __init__(self, workers: int = 3, max_pending: int = 12):
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.pending = []
        self.max_pending = max_pending
        self.written = 0

    def _write(self, path: str, img: np.ndarray) -> None:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(encode_png(img))
        os.replace(tmp, path)

    def submit(self, path: str, taichi_rgb: np.ndarray) -> None:
        img = taichi_rgb_to_image(taichi_rgb)
        self.pending.append(self.pool.submit(self._write, path, img))
        # Bound memory: wait for the oldest frames if encoding falls behind
        while len(self.pending) > self.max_pending:
            self.pending.pop(0).result()
            self.written += 1

    def close(self) -> None:
        for fut in self.pending:
            fut.result()
            self.written += 1
        self.pending = []
        self.pool.shutdown()
