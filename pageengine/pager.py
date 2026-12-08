"""Fixed-size pager on top of a heap file.

Each physical page holds a 4-byte header (type + flags) followed by packed
fragments. Fragment in-page header (8 bytes): payload length, RID, fragment
index. A row is an ordered list of (lpid, offset, length) fragments.
"""
from __future__ import annotations

import os
import struct

from .wal import write_full

PAGE_HDR = struct.Struct(">HH")          # type, flags
FRAG_HDR = struct.Struct(">II")          # payload_len, rid (index lives in the row directory)
HEAP_MAGIC = b"PGEN"
FILE_HDR = struct.Struct(">4sHI")        # magic, page_size, page_count

PAGE_FREE = 0
PAGE_DATA = 1


class Pager:
    def __init__(self, path, page_size, fault=None):
        self.path = path
        self.page_size = page_size
        self.fault = fault
        # page count is authoritative from WAL replay; the file may contain
        # torn pages beyond that limit.
        self.page_count = 0
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        self.physical_reads = 0
        self.physical_writes = 0

    # ---- file header -------------------------------------------------------
    def write_file_header(self):
        hdr = FILE_HDR.pack(HEAP_MAGIC, self.page_size, self.page_count)
        write_full(self.fd, 0, hdr, "heap", self.fault)

    def read_file_header(self):
        blob = os.pread(self.fd, FILE_HDR.size, 0)
        if len(blob) == FILE_HDR.size:
            magic, size, count = FILE_HDR.unpack(blob)
            if magic == HEAP_MAGIC:
                self.page_size = size
                self.page_count = count
                return size, count
        return None, None

    def fsync(self):
        os.fsync(self.fd)

    def close(self):
        os.close(self.fd)

    # ---- raw page I/O ------------------------------------------------------
    def page_offset(self, ppn):
        return FILE_HDR.size + ppn * self.page_size

    def read_page(self, ppn):
        self.physical_reads += 1
        return os.pread(self.fd, self.page_size, self.page_offset(ppn))

    def write_page(self, ppn, blob):
        assert len(blob) == self.page_size
        self.physical_writes += 1
        write_full(self.fd, self.page_offset(ppn), blob, "heap", self.fault)

    def init_page(self, ppn, ptype):
        """Materialize a freshly allocated page (used during replay)."""
        if ppn >= self.page_count:
            self.page_count = ppn + 1
            self.write_file_header()
        self.write_page(ppn, self.new_page_bytes(ptype))

    def new_page_bytes(self, ptype):
        hdr = PAGE_HDR.pack(ptype, 0)
        return hdr + b"\x00" * (self.page_size - len(hdr))

    # ---- in-page packing ---------------------------------------------------
    def usable(self):
        return self.page_size - PAGE_HDR.size

    def parse_page(self, blob):
        ptype, flags = PAGE_HDR.unpack_from(blob, 0)
        off = PAGE_HDR.size
        frags = []
        while off + FRAG_HDR.size <= len(blob):
            plen, rid = FRAG_HDR.unpack_from(blob, off)
            if plen == 0 and rid == 0:
                break
            data_start = off + FRAG_HDR.size
            if data_start + plen > len(blob):
                break
            frags.append((off, rid, plen, blob[data_start:data_start + plen]))
            off = data_start + plen
        used = off
        return ptype, flags, frags, used

    def build_page(self, ptype, entries):
        """entries: list of (rid, payload) packed in order."""
        out = bytearray(PAGE_HDR.pack(ptype, 0))
        for rid, payload in entries:
            out += FRAG_HDR.pack(len(payload), rid)
            out += payload
        if len(out) > self.page_size:
            raise ValueError("page overflow")
        out += b"\x00" * (self.page_size - len(out))
        return bytes(out)

    def read_fragment(self, ppn, off, length):
        """Read one fragment; charged as a page read (extra-read accounting)."""
        self.physical_reads += 1
        start = self.page_offset(ppn) + off + FRAG_HDR.size
        return os.pread(self.fd, length, start)
