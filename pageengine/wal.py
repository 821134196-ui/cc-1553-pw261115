"""Write-ahead log: frame codec, append-only writer, fault injection.

Frame layout:
    MAGIC(4) | payload_len(4) | payload(json) | crc32(4)

A short write that tears a frame leaves a bad length/CRC at the tail; the
reader stops at the first invalid frame and reports the valid byte length so
recovery can truncate the file.
"""
from __future__ import annotations

import json
import os
import struct
import zlib

MAGIC = b"WALF"
_HDR = struct.Struct(">4sI")
_CRC = struct.Struct(">I")

# Frame type constants
T_META = "meta"
T_BEGIN = "begin"
T_COMMIT = "commit"
T_PAGE_IMAGE = "page_image"
T_LPID_ADD = "lpid_add"
T_MAP_PUBLISH = "map_publish"
T_ROW_INSTALL = "row_install"
T_FRAG_MOVE = "frag_move"
T_ROW_TRIM = "row_trim"
T_QUARANTINE = "quarantine"
T_PAGE_FREE = "page_free"
T_READER_BEGIN = "reader_begin"
T_READER_END = "reader_end"


class SimulatedCrash(Exception):
    """Raised after a fault controller performs a partial write.

    The engine process is considered dead at this point: in-memory state must
    be discarded and recovery started from disk.
    """


class _CrashIntent(Exception):
    """Internal signal between FaultController.limit and write_full."""


class FaultController:
    """Stateful write-fault policy.

    rules: list of {"where": "heap"|"wal", "nth": int, "action": "short"|"crash"}
        - "short": that write is shrunk to half; the caller's retry loop is
          expected to finish it.
        - "crash": one byte is written and SimulatedCrash is raised.
    Rules are one-shot and counted independently per target file.
    """

    def __init__(self, rules=()):
        self.rules = list(rules)
        self.fired = set()
        self.counts = {}

    def limit(self, where, chunk):
        nth = self.counts.get(where, 0) + 1
        self.counts[where] = nth
        for i, rule in enumerate(self.rules):
            if i in self.fired:
                continue
            if rule["where"] == where and rule["nth"] == nth:
                self.fired.add(i)
                if rule["action"] == "short":
                    return chunk[: max(1, len(chunk) // 2)]
                raise _CrashIntent(rule)
        return chunk


def write_full(fd, offset, data, where, fault):
    """Pwrite all of data, retrying ordinary short writes.

    A "crash" rule performs a one-byte partial write and raises
    SimulatedCrash to model power loss mid-write.
    """
    pos = 0
    while pos < len(data):
        try:
            chunk = fault.limit(where, data[pos:]) if fault else data[pos:]
        except _CrashIntent:
            os.pwrite(fd, data[pos:pos + 1], offset + pos)
            os.fsync(fd)
            raise SimulatedCrash(
                f"simulated crash during {where} write at offset {offset + pos}"
            )
        n = os.pwrite(fd, chunk, offset + pos)
        if n <= 0:
            raise OSError("pwrite returned non-positive")
        pos += n


def encode(typ, payload):
    body = json.dumps({"t": typ, "p": payload}, separators=(",", ":")).encode()
    return MAGIC + struct.pack(">I", len(body)) + body + _CRC.pack(zlib.crc32(body) & 0xFFFFFFFF)


def read_frames(path):
    """Return (frames, valid_len).

    frames is a list of (seq, typ, payload). Parsing stops at the first torn
    or unknown frame; valid_len is the byte offset just past the last good
    frame, suitable for truncation.
    """
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except FileNotFoundError:
        return [], 0
    frames = []
    pos = 0
    seq = 0
    while pos + _HDR.size <= len(blob):
        magic, length = _HDR.unpack_from(blob, pos)
        end = pos + _HDR.size + length + _CRC.size
        if magic != MAGIC or end > len(blob):
            break
        body = blob[pos + _HDR.size: pos + _HDR.size + length]
        (crc,) = _CRC.unpack_from(blob, pos + _HDR.size + length)
        if zlib.crc32(body) & 0xFFFFFFFF != crc:
            break
        try:
            msg = json.loads(body)
        except json.JSONDecodeError:
            break
        frames.append((seq, msg["t"], msg["p"]))
        seq += 1
        pos = end
    return frames, pos


class Wal:
    """Append-only WAL stored in its own file."""

    def __init__(self, path, fault=None):
        self.path = path
        self.fault = fault
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        self.size = os.fstat(self.fd).st_size

    def append(self, typ, payload):
        frame = encode(typ, payload)
        write_full(self.fd, self.size, frame, "wal", self.fault)
        self.size += len(frame)

    def fsync(self):
        os.fsync(self.fd)

    def truncate(self, valid_len):
        os.ftruncate(self.fd, valid_len)
        self.size = valid_len

    def close(self):
        os.close(self.fd)
