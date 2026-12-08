"""Page-based variable-length record storage engine.

Guarantees exercised by the test suite:

* Records are sequences of fragments packed into fixed-size pages; the page
  size is configurable and persisted.
* The logical->physical page map is versioned. A read transaction pins one
  map version at begin time and always resolves pages through that snapshot,
  even while a writer moves fragments to new pages.
* Long records can be updated two ways:
    - full row rewrite  -> measures peak space
    - piecewise fragment migration -> measures extra reads; intermediate
      committed versions reference both old and new pages.
* Pages vacated by migration are quarantined with the first map version that
  no longer needs them. They are neither reclaimed nor handed out while any
  reader may still resolve them.
* Every mutation is WAL framed with CRC. A torn frame is truncated on open
  and only committed transactions are redone, so a crash halfway through a
  piecewise migration rolls back to the last committed step.
"""
from __future__ import annotations

import bisect
import os

from . import wal as wallib
from .pager import Pager, PAGE_DATA, FILE_HDR, FRAG_HDR, PAGE_HDR


class ReaderToken:
    def __init__(self, name, version):
        self.name = name
        self.version = version

    def __repr__(self):
        return f"ReaderToken({self.name!r}, v{self.version})"


class StorageEngine:
    def __init__(self, dirpath, page_size=128, fault_rules=()):
        os.makedirs(dirpath, exist_ok=True)
        self.dirpath = dirpath
        self.heap_path = os.path.join(dirpath, "engine.heap")
        self.wal_path = os.path.join(dirpath, "engine.wal")
        self.fault = wallib.FaultController(fault_rules)
        self._requested_size = page_size

        # ---- in-memory state (rebuilt from WAL on open) -------------------
        self.map_versions = [{}]            # index == map version
        self._pending_adds = {}             # lpid -> ppn inside open txn
        self.pages = {}                     # lpid -> {"ppn","ptype","items","used"}
        self.ppn_owner = {}                 # ppn -> lpid (1:1)
        self.row_hist = {}                  # rid -> [(version, [frag,...])]
        self.readers = {}                   # token -> version
        self.quarantine = {}                # lpid -> {"ppn","obsolete_from"}
        self.free_pages = []                # ppns reusable
        self.next_lpid = 0
        self._next_txn = 1
        self._next_reader = 1
        self.peak_pages = 0
        self.peak_bytes = 0

        self._open()

    # ======================================================================
    # Open / crash recovery
    # ======================================================================
    def _open(self):
        existed = os.path.exists(self.wal_path)
        self.wal = wallib.Wal(self.wal_path, self.fault)
        frames, valid_len = wallib.read_frames(self.wal_path)
        if valid_len < self.wal.size:
            # torn tail from a crash: drop it
            self.wal.truncate(valid_len)

        page_size = self._requested_size
        for _, typ, p in frames:
            if typ == wallib.T_META:
                page_size = p["page_size"]
                break
        if existed and self._requested_size != page_size:
            raise ValueError(
                f"page_size mismatch: requested {self._requested_size}, "
                f"store has {page_size}"
            )
        self.page_size = page_size
        self.pager = Pager(self.heap_path, page_size, self.fault)
        self.pager.read_file_header()

        if not existed:
            self._emit(wallib.T_META, {"page_size": page_size})
            self.wal.fsync()
            return

        # ---- redo only committed transactions -----------------------------
        committed = set()
        current_txn = None
        for _, typ, p in frames:
            if typ == wallib.T_BEGIN:
                current_txn = p["txn"]
            elif typ == wallib.T_COMMIT:
                committed.add(p["txn"])
                current_txn = None
        current_txn = None
        freed_ppns = set()
        # page count is rebuilt from committed page images only, so a page
        # created by an uncommitted (torn) transaction never extends the file
        committed_page_count = 0
        for seq, typ, p in frames:
            if typ == wallib.T_BEGIN:
                current_txn = p["txn"]
                continue
            if typ == wallib.T_COMMIT:
                current_txn = None
                continue
            if typ in (wallib.T_META, wallib.T_READER_BEGIN,
                       wallib.T_READER_END, wallib.T_PAGE_FREE):
                self._apply(typ, p, replay=True)
                if typ == wallib.T_PAGE_FREE:
                    freed_ppns.add(p["ppn"])
                continue
            if current_txn in committed:
                self._apply(typ, p, replay=True)
                if typ == wallib.T_PAGE_IMAGE:
                    committed_page_count = max(
                        committed_page_count, p["ppn"] + 1
                    )
        self.pager.page_count = committed_page_count

        # rebuild free list from the committed page count minus anything that
        # remains mapped, quarantined, or was explicitly retired via WAL
        max_ppn = committed_page_count - 1
        live_ppns = set(self.map_versions[-1].values()) | {
            q["ppn"] for q in self.quarantine.values()
        }
        self.free_pages = [
            p for p in range(max_ppn + 1)
            if p not in live_ppns or p in freed_ppns
        ]
        self._sample()
        # drop torn heap tail (pages from uncommitted txns / partial writes)
        wanted = FILE_HDR.size + committed_page_count * self.page_size
        if os.fstat(self.pager.fd).st_size > wanted:
            os.ftruncate(self.pager.fd, wanted)
        self.pager.write_file_header()

    def close(self):
        self.wal.fsync()
        self.pager.fsync()
        self.wal.close()
        self.pager.close()

    # ======================================================================
    # WAL emit / apply (single mutation path, shared by live and replay)
    # ======================================================================
    def _emit(self, typ, payload):
        self.wal.append(typ, payload)
        self._apply(typ, payload, replay=False)

    def _apply(self, typ, p, replay):
        if typ == wallib.T_META:
            return
        if typ == wallib.T_PAGE_IMAGE:
            self._apply_page_image(p, replay)
        elif typ == wallib.T_LPID_ADD:
            self._pending_adds[p["lpid"]] = p["ppn"]
        elif typ == wallib.T_MAP_PUBLISH:
            new_map = dict(self.map_versions[-1])
            new_map.update(self._pending_adds)
            self.map_versions.append(new_map)
            self._pending_adds = {}
        elif typ == wallib.T_ROW_INSTALL:
            entry = (p["version"], [dict(f) for f in p["frags"]])
            hist = self.row_hist.setdefault(p["rid"], [])
            if not hist:
                hist.append(entry)                  # first installation
            elif hist[-1][0] < entry[0]:
                hist.append(entry)                  # later rewrite: new version
            # equal-or-older version is a replayed duplicate: ignore
        elif typ == wallib.T_FRAG_MOVE:
            hist = self.row_hist[p["rid"]]
            desc = [dict(f) for f in hist[-1][1]]
            desc[p["index"]] = {
                "lpid": p["new_lpid"], "off": p["off"], "len": p["len"],
            }
            hist.append((p["version"], desc))
        elif typ == wallib.T_ROW_TRIM:
            hist = self.row_hist[p["rid"]]
            desc = [dict(f) for f in hist[-1][1]][: p["n"]]
            hist.append((p["version"], desc))
        elif typ == wallib.T_QUARANTINE:
            self.quarantine[p["lpid"]] = {
                "ppn": p["ppn"], "obsolete_from": p["obsolete_from"],
            }
        elif typ == wallib.T_PAGE_FREE:
            # definitive retirement: the logical page stops existing and its
            # physical page returns to the free pool
            self.quarantine.pop(p["lpid"], None)
            self.pages.pop(p["lpid"], None)
            self.ppn_owner.pop(p["ppn"], None)
        elif typ == wallib.T_READER_BEGIN:
            self.readers[p["token"]] = p["version"]
        elif typ == wallib.T_READER_END:
            self.readers.pop(p["token"], None)
        elif typ in (wallib.T_BEGIN, wallib.T_COMMIT):
            pass
        else:
            raise AssertionError(f"unknown frame {typ}")

    def _apply_page_image(self, p, replay):
        import base64
        lpid, ppn = p["lpid"], p["ppn"]
        items = [(rid, base64.b64decode(b64)) for rid, b64 in p["items"]]
        used = PAGE_HDR.size + sum(FRAG_HDR.size + len(d) for _, d in items)
        if replay:
            # redo: restore the committed page image on disk
            if ppn >= self.pager.page_count:
                self.pager.page_count = ppn + 1
                self.pager.write_file_header()
            blob = self.pager.build_page(p["ptype"], items)
            self.pager.write_page(ppn, blob)
        page = self.pages.get(lpid)
        if page is None:
            page = {"ppn": ppn, "ptype": p["ptype"], "items": [], "used": 0}
            self.pages[lpid] = page
            self.ppn_owner[ppn] = lpid
            self.next_lpid = max(self.next_lpid, lpid + 1)
        page["items"] = items
        page["used"] = used
        self._sample()

    def _sample(self):
        count = max(self.pager.page_count, max(self.ppn_owner, default=-1) + 1)
        if count > self.peak_pages:
            self.peak_pages = count
            self.peak_bytes = FILE_HDR.size + count * self.page_size

    # ======================================================================
    # Transactions
    # ======================================================================
    def _begin(self):
        txn = self._next_txn
        self._next_txn += 1
        self._pending_adds = {}
        self.wal.append(wallib.T_BEGIN, {"txn": txn})
        return txn

    def _commit(self, txn):
        self.wal.append(wallib.T_COMMIT, {"txn": txn})
        self.wal.fsync()
        self.pager.fsync()
        self._sample()

    def _abort_on_error(self, txn):
        # Ordinary (non-crash) failure: nothing after this txn's BEGIN is
        # visible until its COMMIT, so just drop pending bookkeeping.
        self._pending_adds = {}

    # ==================================================================
    # Page / fragment allocation
    # ==================================================================
    def _blocked_ppns(self):
        """Physical pages reachable through any live reader's map snapshot."""
        blocked = set()
        for rv in self.readers.values():
            blocked.update(self.map_versions[rv].values())
        return blocked

    def _new_page(self, ptype=PAGE_DATA, raw=False):
        blocked = self._blocked_ppns()
        quarantined = {q["ppn"] for q in self.quarantine.values()}
        ppn = None
        if not raw:
            while self.free_pages:
                candidate = self.free_pages.pop(0)
                if candidate not in blocked and candidate not in quarantined:
                    ppn = candidate
                    break
        if ppn is None:
            ppn = self.pager.page_count
            self.pager.page_count += 1
            self.pager.write_file_header()
        assert ppn not in blocked, "allocated a page still pinned by a reader"
        lpid = self.next_lpid
        self.next_lpid += 1
        self._write_page(lpid, ppn, ptype, [])
        self._emit(wallib.T_LPID_ADD, {"lpid": lpid, "ppn": ppn})
        return lpid

    def _write_page(self, lpid, ppn, ptype, items):
        import base64
        payload = [
            [rid, base64.b64encode(data).decode("ascii")] for rid, data in items
        ]
        self._emit(wallib.T_PAGE_IMAGE, {
            "lpid": lpid, "ppn": ppn, "ptype": ptype, "items": payload,
        })
        blob = self.pager.build_page(ptype, items)
        self.pager.write_page(ppn, blob)

    def _allocate_fragment(self, rid, data, exclude_lpids=(), force_fresh=False):
        """Append (rid, data) into a page visible to no live reader.

        exclude_lpids forces relocation off specific logical pages;
        force_fresh allocates a brand-new physical page (piecewise migration
        uses it so each move really lands on a new page and the 1:1
        lpid<->ppn invariant holds, keeping source pages identifiable for
        quarantine).
        """
        blocked = self._blocked_ppns()
        excluded = set(exclude_lpids)
        need = FRAG_HDR.size + len(data)
        if not force_fresh:
            for lpid, page in self.pages.items():
                if lpid in excluded or lpid in self.quarantine:
                    continue
                if page["ppn"] in blocked or page["ptype"] != PAGE_DATA:
                    continue
                if self.page_size - page["used"] >= need:
                    off = page["used"]
                    items = page["items"] + [(rid, data)]
                    self._write_page(lpid, page["ppn"], PAGE_DATA, items)
                    return {"lpid": lpid, "off": off, "len": len(data)}
        lpid = self._new_page(PAGE_DATA, raw=force_fresh)
        page = self.pages[lpid]
        off = page["used"]
        self._write_page(lpid, page["ppn"], PAGE_DATA, [(rid, data)])
        return {"lpid": lpid, "off": off, "len": len(data)}

    def _max_payload(self):
        return self.page_size - PAGE_HDR.size - FRAG_HDR.size

    def _chunks(self, value):
        cap = self._max_payload()
        return [value[i:i + cap] for i in range(0, len(value), cap)]

    def _write_value(self, rid, value):
        return [self._allocate_fragment(rid, chunk) for chunk in self._chunks(value)]

    # ==================================================================
    # Versioned row access
    # ==================================================================
    def _descriptor(self, rid, version=None):
        hist = self.row_hist[rid]
        if version is None:
            return list(hist[-1][1])
        versions = [v for v, _ in hist]
        idx = bisect.bisect_right(versions, version) - 1
        if idx < 0:
            raise KeyError(f"row {rid} not visible at version {version}")
        return [dict(f) for f in hist[idx][1]]

    def current_version(self):
        return len(self.map_versions) - 1

    def begin_read(self):
        token = f"r{self._next_reader}"
        self._next_reader += 1
        rv = self.current_version()
        # durable: the pin must survive a crash/restart
        self._emit(wallib.T_READER_BEGIN, {"token": token, "version": rv})
        self.wal.fsync()
        return ReaderToken(token, rv)

    def end_read(self, token):
        name = token.name if isinstance(token, ReaderToken) else token
        self._emit(wallib.T_READER_END, {"token": name})
        self.wal.fsync()
        self._reclaim_eligible()

    def get(self, rid, token=None):
        rv = token.version if isinstance(token, ReaderToken) else (
            token if token is not None else self.current_version()
        )
        desc = self._descriptor(rid, rv)
        pmap = self.map_versions[rv]
        out = bytearray()
        for frag in desc:
            ppn = pmap[frag["lpid"]]
            out += self.pager.read_fragment(ppn, frag["off"], frag["len"])
        return bytes(out)

    def placement(self, rid):
        """Resolve every current fragment to its physical location."""
        pmap = self.map_versions[-1]
        return [
            {
                "index": i,
                "lpid": f["lpid"],
                "ppn": pmap[f["lpid"]],
                "offset": f["off"],
                "length": f["len"],
            }
            for i, f in enumerate(self._descriptor(rid))
        ]

    # ==================================================================
    # Quarantine / reclamation
    # ==================================================================
    def _lpid_still_used(self, lpid):
        for hist in self.row_hist.values():
            if any(f["lpid"] == lpid for f in hist[-1][1]):
                return True
        return False

    def _quarantine(self, lpid, obsolete_from):
        """Quarantine a page the caller has just vacated.

        Must be called *after* the new row descriptor has been installed so
        the page is no longer referenced by the live descriptor.
        """
        if lpid in self.quarantine or self._lpid_still_used(lpid):
            return
        ppn = self.map_versions[-1][lpid]
        self._emit(wallib.T_QUARANTINE, {
            "lpid": lpid, "ppn": ppn, "obsolete_from": obsolete_from,
        })

    def reclaimable(self):
        """Report each quarantined page and whether it may be recycled now."""
        oldest = min(self.readers.values(), default=None)
        report = []
        for lpid, q in sorted(self.quarantine.items()):
            if oldest is None:
                eligible = True
                reason = "no live readers"
            elif oldest >= q["obsolete_from"]:
                eligible = True
                reason = f"oldest reader v{oldest} >= obsolete v{q['obsolete_from']}"
            else:
                eligible = False
                reason = (
                    f"pinned: reader v{oldest} precedes obsolete "
                    f"v{q['obsolete_from']}"
                )
            report.append({
                "lpid": lpid, "ppn": q["ppn"],
                "obsolete_from": q["obsolete_from"],
                "eligible": eligible, "reason": reason,
            })
        return report

    def _reclaim_eligible(self):
        """Definitively retire every quarantine entry readers no longer pin.

        The retirement is a standalone WAL frame: the logical page ceases to
        exist and its physical page returns to the free pool. Emitted outside
        any transaction so recovery never depends on a surrounding COMMIT.
        """
        reclaimed = []
        for entry in self.reclaimable():
            if not entry["eligible"]:
                continue
            lpid = entry["lpid"]
            ppn = self.quarantine.pop(lpid)["ppn"]
            self._emit(wallib.T_PAGE_FREE, {"lpid": lpid, "ppn": ppn})
            self.pages.pop(lpid, None)
            self.ppn_owner.pop(ppn, None)
            self.free_pages.append(ppn)
            reclaimed.append(lpid)
        return reclaimed

    def reclaim_quarantine(self):
        return self._reclaim_eligible()

    # ==================================================================
    # Strategy 1: full row rewrite
    # ==================================================================
    def _read_source(self, rid, desc):
        """Relocation read of the current row; each source page once."""
        pmap = self.map_versions[-1]
        seen = set()
        for frag in desc:
            ppn = pmap[frag["lpid"]]
            if ppn in seen:
                continue
            seen.add(ppn)
            self.pager.read_fragment(ppn, frag["off"], frag["len"])

    def put(self, rid, value):
        """Insert/replace a record with a full rewrite. Returns metrics."""
        reads_before = self.pager.physical_reads
        self._reclaim_eligible()
        txn = self._begin()
        try:
            old_desc = self._descriptor(rid) if rid in self.row_hist else []
            old_lpids = {f["lpid"] for f in old_desc}
            if old_desc:
                self._read_source(rid, old_desc)
            new_frags = self._write_value(rid, value)
            version = len(self.map_versions)          # version about to be created
            self._emit(wallib.T_MAP_PUBLISH, {"txn": txn, "version": version})
            self._emit(wallib.T_ROW_INSTALL, {
                "rid": rid, "frags": new_frags, "version": version,
            })
            # quarantine based on the *new* descriptor: pages it no longer
            # references are the ones this rewrite vacated
            new_lpids = {f["lpid"] for f in new_frags}
            for lpid in old_lpids - new_lpids:
                self._quarantine(lpid, version)
            self._commit(txn)
        except wallib.SimulatedCrash:
            raise
        except Exception:
            self._abort_on_error(txn)
            raise
        return {
            "strategy": "full_rewrite",
            "extra_reads": self.pager.physical_reads - reads_before,
            "peak_pages": self.peak_pages,
            "peak_bytes": self.peak_bytes,
        }

    # ==================================================================
    # Strategy 2: piecewise fragment migration
    # ==================================================================
    def migrate_pieces(self, rid, new_value, crash_after_step=None,
                       crash_target="heap"):
        """Migrate one fragment per committed transaction.

        Each intermediate committed version reads back identically while its
        descriptor points at a mix of old and new pages. If
        crash_after_step=k, a crash fault is injected during step k+1
        (0-based); recovery restores the state as of step k.
        """
        old_desc = self._descriptor(rid)
        new_chunks = self._chunks(new_value)
        m, n = len(old_desc), len(new_chunks)
        # Moved fragments keep their bytes; only the final step reshapes the
        # row, so the shared prefix must be identical. These validation reads
        # are outside the migration's extra-read accounting window.
        prefix_data = []
        for i in range(min(m, n)):
            old = old_desc[i]
            ppn = self.map_versions[-1][old["lpid"]]
            old_bytes = self.pager.read_fragment(ppn, old["off"], old["len"])
            if old_bytes != new_chunks[i]:
                raise ValueError(
                    "piecewise migration requires identical shared-prefix "
                    f"fragments; fragment {i} differs"
                )
            prefix_data.append(old_bytes)
        steps = []
        reads_before = self.pager.physical_reads
        self._reclaim_eligible()

        total_steps = min(m, n) + 1                 # moves + final reshape
        if crash_after_step is not None and not (
            0 <= crash_after_step < total_steps
        ):
            raise ValueError(
                f"crash_after_step={crash_after_step} out of range "
                f"[0, {total_steps - 1}]"
            )

        def arm_crash():
            # fire on the next real write to the target file, whatever frame
            # or page that turns out to be (a trim step only writes WAL)
            base = self.fault.counts.get(crash_target, 0)
            self.fault.rules.append({
                "where": crash_target, "nth": base + 1, "action": "crash",
            })
        for i in range(min(m, n)):
            if crash_after_step is not None and i == crash_after_step:
                arm_crash()
            txn = self._begin()
            try:
                # read the *current* descriptor: earlier steps already moved
                # prefix fragments, so index i now resolves to its live entry
                old = self._descriptor(rid)[i]
                # relocation read of the source fragment (charged)
                self.pager.read_fragment(
                    self.map_versions[-1][old["lpid"]], old["off"], old["len"]
                )
                # never pack the new fragment onto a page the row still uses;
                # a migration move always lands on a fresh page
                current_lpids = {f["lpid"] for f in self._descriptor(rid)}
                new_frag = self._allocate_fragment(
                    rid, prefix_data[i],
                    exclude_lpids=current_lpids, force_fresh=True,
                )
                version = len(self.map_versions)
                self._emit(wallib.T_MAP_PUBLISH, {"txn": txn, "version": version})
                self._emit(wallib.T_FRAG_MOVE, {
                    "rid": rid, "index": i,
                    "old_lpid": old["lpid"], "new_lpid": new_frag["lpid"],
                    "off": new_frag["off"], "len": new_frag["len"],
                    "version": version,
                })
                self._quarantine(old["lpid"], version)
                self._commit(txn)
            except wallib.SimulatedCrash:
                raise
            except Exception:
                self._abort_on_error(txn)
                raise
            steps.append({
                "step": i,
                "version": len(self.map_versions) - 1,
                "page_count": self.pager.page_count,
                "quarantined": len(self.quarantine),
            })
        # final step: shrink (or grow) the record to its new shape
        if crash_after_step is not None and crash_after_step == min(m, n):
            # a pure trim writes no heap pages, so a heap-targeted fault has
            # nothing to hit; route the injection at the WAL instead
            target = "wal" if crash_target == "heap" and n <= m else crash_target
            base = self.fault.counts.get(target, 0)
            self.fault.rules.append({
                "where": target, "nth": base + 1, "action": "crash",
            })
        txn = self._begin()
        try:
            version = len(self.map_versions)
            extra = []
            if n > m:
                extra = [
                    self._allocate_fragment(rid, chunk)
                    for chunk in new_chunks[m:]
                ]
            self._emit(wallib.T_MAP_PUBLISH, {"txn": txn, "version": version})
            if n < m:
                # pages of the fragments about to be trimmed are vacated here
                current = self._descriptor(rid)
                self._emit(wallib.T_ROW_TRIM, {"rid": rid, "n": n, "version": version})
                for f in current[n:]:
                    self._quarantine(f["lpid"], version)
            elif n > m:
                desc = self._descriptor(rid) + extra
                self._emit(wallib.T_ROW_INSTALL, {
                    "rid": rid, "frags": desc, "version": version,
                })
            else:
                # identical fragment count: last move already installed shape
                pass
            self._commit(txn)
        except wallib.SimulatedCrash:
            raise
        except Exception:
            self._abort_on_error(txn)
            raise

        return {
            "strategy": "piecewise",
            "steps": steps,
            "extra_reads": self.pager.physical_reads - reads_before,
            "peak_pages": self.peak_pages,
            "peak_bytes": self.peak_bytes,
        }

    # ==================================================================
    # Introspection / counters
    # ==================================================================
    def reset_counters(self):
        self.pager.physical_reads = 0
        self.pager.physical_writes = 0

    def stats(self):
        live = set(self.map_versions[-1].values())
        return {
            "page_size": self.page_size,
            "page_count": self.pager.page_count,
            "allocated_high_water": self.pager.page_count,
            "live_pages": len(live),
            "quarantined_pages": len(self.quarantine),
            "free_pages_held": len(self.free_pages),
            "map_versions": len(self.map_versions),
            "rows": {rid: len(h[-1][1]) for rid, h in self.row_hist.items()},
            "readers": dict(self.readers),
            "quarantine": self.reclaimable(),
            "free_pages": list(self.free_pages),
            "peak_pages": self.peak_pages,
            "peak_bytes": self.peak_bytes,
            "physical_reads": self.pager.physical_reads,
        }
