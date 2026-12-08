"""End-to-end tests for the page storage engine.

Run from /workspace:
    python3 -I -m unittest discover -s tests -v
"""
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pageengine import StorageEngine, SimulatedCrash, ReaderToken
from pageengine import wal as wallib
from pageengine.pager import FILE_HDR

PAYLOAD = 116                       # one full fragment at page size 128
PAGE_SIZE = 128
FRAGS = 6
LONG = bytes((i % 251 for i in range(PAYLOAD * FRAGS)))      # 696 bytes, 6 pages
SHORT = LONG[: PAYLOAD * 3]                                  # 348 bytes, 3 pages
MARK = b"Z" * PAYLOAD


def chunked(value, page_size=PAGE_SIZE):
    cap = page_size - 4 - 8
    return [value[i:i + cap] for i in range(0, len(value), cap)]


class EngineTestBase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="pgtest-")
        self.path = os.path.join(self.root, "db")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def open(self, page_size=PAGE_SIZE, fault_rules=()):
        return StorageEngine(self.path, page_size=page_size,
                             fault_rules=fault_rules)


class TestBasics(EngineTestBase):
    def test_variable_length_persistence_and_reopen(self):
        eng = self.open()
        rid = 1
        for value in (b"", b"x", b"y" * 50, LONG, LONG + b"tail" * 40):
            eng.put(rid, value)
            self.assertEqual(eng.get(rid), value)
            placement = eng.placement(rid)
            self.assertEqual(sum(p["length"] for p in placement), len(value))
        eng.close()

        eng = self.open()
        self.assertEqual(eng.get(rid), LONG + b"tail" * 40)
        # a fresh record interleaved onto recycled-ish space still works
        eng.put(7, b"another row")
        self.assertEqual(eng.get(7), b"another row")
        eng.close()

    def test_page_size_is_configurable_and_persisted(self):
        for ps in (64, 128, 256):
            path = os.path.join(self.root, f"db{ps}")
            eng = StorageEngine(path, page_size=ps)
            eng.put(1, LONG)
            frags = eng.placement(1)
            self.assertEqual(ps, eng.page_size)
            self.assertTrue(all(f["length"] <= ps - 12 for f in frags))
            eng.close()

            reopened = StorageEngine(path, page_size=ps)
            self.assertEqual(reopened.page_size, ps)
            self.assertEqual(reopened.get(1), LONG)
            reopened.close()

        path = os.path.join(self.root, "dbmismatch")
        eng = StorageEngine(path, page_size=128)
        eng.close()
        with self.assertRaises(ValueError):
            StorageEngine(path, page_size=64)


class TestSnapshotReaders(EngineTestBase):
    def test_reader_keeps_old_mapping_while_writer_moves_pages(self):
        eng = self.open()
        eng.put(1, LONG)
        before = eng.placement(1)
        token = eng.begin_read()           # pins map v1
        old_ppns = [p["ppn"] for p in before]

        # full rewrite to a different layout; old pages get quarantined
        eng.put(1, LONG + MARK)
        self.assertEqual(eng.get(1, token), LONG)        # old snapshot value
        after = eng.placement(1)
        new_ppns = [p["ppn"] for p in after]
        self.assertTrue(set(old_ppns).isdisjoint(new_ppns))

        report = {r["ppn"]: r for r in eng.reclaimable()}
        for ppn in old_ppns:
            self.assertIn(ppn, report)
            self.assertFalse(report[ppn]["eligible"],
                             "page pinned by a live reader must not be reclaimable")

        # pages pinned by the reader cannot back the next record
        eng.put(2, b"Q" * PAYLOAD)
        used = {p["ppn"] for p in eng.placement(2)}
        self.assertTrue(used.isdisjoint(set(old_ppns)))

        eng.end_read(token)
        # ending the last reader immediately recycles every vacated page
        self.assertEqual(eng.reclaimable(), [])
        # six old ppns are now on the free list, ready for later records
        self.assertEqual(len(eng.free_pages), FRAGS)
        eng.close()

    def test_reader_pin_survives_restart(self):
        eng = self.open()
        eng.put(1, LONG)
        token = eng.begin_read()
        rv = token.version
        eng.close()

        eng = self.open()
        self.assertIn(token.name, eng.readers)
        self.assertEqual(eng.readers[token.name], rv)
        self.assertEqual(eng.get(1, token), LONG)
        eng.end_read(token)
        eng.close()


class TestStrategies(EngineTestBase):
    def test_full_rewrite_peak_space(self):
        # Full rewrite materializes the entire new layout before the old one
        # is quarantined, so the peak footprint is old + new pages even with
        # no reader (the reader-pinned case below is identical here). This is
        # the space cost that piecewise migration avoids.
        eng = self.open()
        eng.put(1, LONG)
        self.assertEqual(eng.pager.page_count, FRAGS)
        eng.reset_counters()
        metrics = eng.put(1, LONG + MARK)
        self.assertEqual(metrics["strategy"], "full_rewrite")
        self.assertEqual(eng.peak_pages, FRAGS * 2 + 1)
        # after commit, the six old pages are quarantined and recyclable
        self.assertEqual(len(eng.reclaimable()), FRAGS)
        # relocation touched each of the 6 source pages exactly once
        self.assertEqual(metrics["extra_reads"], FRAGS)
        self.assertEqual(eng.get(1), LONG + MARK)
        eng.reclaim_quarantine()
        eng.close()

    def test_full_rewrite_peak_space_with_reader_holds_old_mapping(self):
        # A reader pinning the old mapping forces old and new layouts to
        # coexist: the true worst-case peak (old + new pages).
        eng = self.open()
        eng.put(1, LONG)
        token = eng.begin_read()
        eng.reset_counters()
        metrics = eng.put(1, LONG + MARK)      # 7 new fragments
        self.assertEqual(eng.peak_pages, FRAGS * 2 + 1)
        self.assertEqual(eng.peak_bytes,
                         FILE_HDR.size + eng.peak_pages * PAGE_SIZE)
        self.assertEqual(metrics["extra_reads"], FRAGS)
        self.assertEqual(eng.get(1, token), LONG)
        self.assertEqual(eng.get(1), LONG + MARK)
        eng.end_read(token)
        eng.close()

    def test_piecewise_migration_extra_reads_and_hybrid_mapping(self):
        eng = self.open()
        eng.put(1, LONG)
        original = eng.placement(1)
        eng.reset_counters()

        metrics = eng.migrate_pieces(1, SHORT)
        self.assertEqual(metrics["strategy"], "piecewise")
        # each moved fragment costs one relocation read: 3 moves
        self.assertEqual(metrics["extra_reads"], 3)
        # peak footprint is far below the full-rewrite case: old pages leave
        # only as new ones arrive (peak <= 6 old + 3 new).
        self.assertLessEqual(eng.peak_pages, FRAGS + 3)
        self.assertEqual(eng.get(1), SHORT)

        # after completion, surviving fragments live on the *new* pages while
        # all six original pages are quarantined (the row was shortened, so
        # no fragment references any of them)
        final = eng.placement(1)
        self.assertEqual(len(final), 3)
        quarantined = {r["ppn"] for r in eng.reclaimable()}
        old_ppns = {p["ppn"] for p in original}
        final_ppns = {p["ppn"] for p in final}
        self.assertEqual(quarantined, old_ppns)
        self.assertEqual(len(quarantined), FRAGS)
        self.assertTrue(final_ppns.isdisjoint(quarantined))
        eng.close()

    def test_hybrid_intermediate_visible_to_new_reader(self):
        eng = self.open()
        eng.put(1, LONG)
        # drive the migration manually step by step using internals
        old_desc = eng._descriptor(1)
        prefix = [
            eng.pager.read_fragment(eng.map_versions[-1][f["lpid"]],
                                    f["off"], f["len"])
            for f in old_desc
        ]
        # commit two of six moves, then inspect the hybrid descriptor
        for i in range(2):
            txn = eng._begin()
            old = old_desc[i]
            frag = eng._allocate_fragment(1, prefix[i], force_fresh=True)
            version = len(eng.map_versions)
            eng._emit(wallib.T_MAP_PUBLISH, {"txn": txn, "version": version})
            eng._emit(wallib.T_FRAG_MOVE, {
                "rid": 1, "index": i, "old_lpid": old["lpid"],
                "new_lpid": frag["lpid"], "off": frag["off"],
                "len": frag["len"], "version": version,
            })
            eng._quarantine(old["lpid"], version)
            eng._commit(txn)

        placement = eng.placement(1)
        old_ppns = {eng.map_versions[1][f["lpid"]] for f in old_desc}
        newish = [p for p in placement if p["ppn"] not in old_ppns]
        stayers = [p for p in placement if p["ppn"] in old_ppns]
        self.assertEqual(len(newish), 2)
        self.assertEqual(len(stayers), 4)
        # hybrid row reassembles the complete original value for new readers
        self.assertEqual(eng.get(1), LONG)
        # an explicit v1 token reads the *old* descriptor resolved through the
        # old map snapshot: every fragment on an original page
        old_token = ReaderToken("manual", 1)
        self.assertEqual(eng.get(1, old_token), LONG)
        desc_v1 = eng._descriptor(1, 1)
        ppns_v1 = [eng.map_versions[1][f["lpid"]] for f in desc_v1]
        self.assertEqual(set(ppns_v1), set(old_ppns))
        eng.close()


class TestWalIntegrity(EngineTestBase):
    def test_torn_wal_tail_is_truncated_on_open(self):
        from pageengine import wal as wallib
        eng = self.open()
        eng.put(1, LONG)
        eng.close()

        path = os.path.join(self.path, "engine.wal")
        frames, valid_len = wallib.read_frames(path)
        self.assertGreater(len(frames), 0)
        with open(path, "ab") as f:
            f.write(b"WALF\x00\x00\x00\xff" + b"\x11" * 20)  # bad length/CRC

        # reopening must drop the torn tail without losing committed frames
        eng2 = self.open()
        self.assertEqual(eng2.get(1), LONG)
        self.assertEqual(os.path.getsize(path), valid_len)
        eng2.close()


class TestFaultInjection(EngineTestBase):
    def test_retryable_short_write_completes(self):
        # every first write to each file is torn to half; retries finish it
        rules = [
            {"where": "heap", "nth": 1, "action": "short"},
            {"where": "wal", "nth": 1, "action": "short"},
        ]
        eng = self.open(fault_rules=rules)
        eng.put(1, LONG)
        self.assertEqual(eng.get(1), LONG)
        eng.put(1, SHORT)
        self.assertEqual(eng.get(1), SHORT)
        eng.close()

        eng = self.open()
        self.assertEqual(eng.get(1), SHORT)
        eng.close()

    def test_retryable_short_during_migration(self):
        rules = [
            {"where": "heap", "nth": 3, "action": "short"},
            {"where": "wal", "nth": 5, "action": "short"},
        ]
        eng = self.open(fault_rules=rules)
        eng.put(1, LONG)
        metrics = eng.migrate_pieces(1, SHORT)
        self.assertEqual(eng.get(1), SHORT)
        self.assertEqual(len(metrics["steps"]), 3)
        eng.close()

        eng = self.open()
        self.assertEqual(eng.get(1), SHORT)
        eng.close()


class TestLargeRecords(EngineTestBase):
    def test_oversized_record_spans_many_pages_and_survives_restart(self):
        eng = self.open(page_size=64)
        cap = 64 - 4 - 8
        value = bytes((i % 253 for i in range(cap * 25 + 7)))   # 26 fragments
        eng.put(42, value)
        placement = eng.placement(42)
        self.assertEqual(len(placement), 26)
        self.assertEqual(sum(p["length"] for p in placement), len(value))
        self.assertEqual(eng.get(42), value)
        # fragments are packed one per page here (full-size payloads)
        self.assertGreaterEqual(eng.pager.page_count, 26)
        eng.close()

        reopened = self.open(page_size=64)
        self.assertEqual(reopened.get(42), value)
        # grow then shrink across reopen boundaries
        reopened.put(42, value + b"more")
        self.assertEqual(reopened.get(42), value + b"more")
        reopened.close()

        again = self.open(page_size=64)
        again.put(42, b"tiny")
        self.assertEqual(again.get(42), b"tiny")
        again.close()


class TestCrashRecovery(EngineTestBase):
    def _build_with_reader(self):
        eng = self.open()
        eng.put(1, LONG)
        token = eng.begin_read()                 # durable reader pin, v1
        original = eng.placement(1)
        return eng, token, original

    def test_half_migrated_crash_rolls_back_and_keeps_reader_pages(self):
        eng, token, original = self._build_with_reader()
        old_ppns = [p["ppn"] for p in original]

        # crash halfway through the relocation: during the 3rd move (index 2).
        # Steps 0..1 are committed; step 2 is torn and must roll back.
        with self.assertRaises(SimulatedCrash):
            eng.migrate_pieces(1, SHORT, crash_after_step=2)
        wal_fd = eng.wal.fd
        heap_fd = eng.pager.fd
        os.fsync(wal_fd)
        os.fsync(heap_fd)
        eng.wal.close()
        eng.pager.close()

        # ---- recover: torn tail dropped, only committed txns redone -------
        eng2 = self.open()
        self.assertEqual(eng2.get(1), LONG)                  # untrimmed row
        placement = eng2.placement(1)
        self.assertEqual(len(placement), FRAGS)

        # first two fragments moved to new pages; the torn step and all later
        # fragments remain exactly where they were
        moved = placement[:2]
        stayed = placement[2:]
        self.assertTrue(all(p["ppn"] not in old_ppns for p in moved))
        self.assertEqual([p["ppn"] for p in stayed], old_ppns[2:])
        for i, p in enumerate(moved):
            self.assertEqual(p["length"], PAYLOAD)
            data = eng2.pager.read_fragment(p["ppn"], p["offset"], p["length"])
            self.assertEqual(data, LONG[i * PAYLOAD:(i + 1) * PAYLOAD])

        # old reader token replayed from WAL still pins v1
        self.assertIn(token.name, eng2.readers)
        self.assertEqual(eng2.readers[token.name], 1)
        self.assertEqual(eng2.get(1, token), LONG)

        # quarantine bookkeeping: exactly the two fully-vacated old pages
        report = eng2.reclaimable()
        quar_ppns = {r["ppn"]: r for r in report}
        self.assertEqual(len(quar_ppns), 2)
        for ppn in old_ppns[:2]:
            self.assertIn(ppn, quar_ppns)
            self.assertFalse(
                quar_ppns[ppn]["eligible"],
                "vacated page stays non-recyclable while the reader holds v1",
            )
        for ppn in old_ppns[2:]:
            self.assertNotIn(ppn, quar_ppns)

        # the next record must never land on a reader-pinned page
        eng2.put(2, b"R" * PAYLOAD)
        got = {p["ppn"] for p in eng2.placement(2)}
        self.assertTrue(got.isdisjoint(set(old_ppns)))

        # finish after recovery: remaining moves + trim commit cleanly
        eng2.migrate_pieces(1, SHORT)
        self.assertEqual(eng2.get(1), LONG[: PAYLOAD * 3])
        self.assertEqual(eng2.get(1, token), LONG)
        eng2.end_read(token)
        # ending the reader auto-reclaims every vacated page: all six
        # original physical pages must now sit on the free list
        self.assertEqual(eng2.reclaimable(), [])
        self.assertTrue(set(old_ppns).issubset(set(eng2.free_pages)))
        eng2.close()

        # final restart: shortened value persists; after all old pages were
        # retired they are reused for new records
        eng3 = self.open()
        self.assertEqual(eng3.get(1), SHORT)
        self.assertEqual(len(eng3.placement(1)), 3)
        eng3.put(3, b"S" * PAYLOAD)
        used = {p["ppn"] for p in eng3.placement(3)}
        # recycled pages are now fair game: row 3 lands on a retired ppn
        # (anything below the high-water mark rather than a fresh tail page)
        high_water = eng3.pager.page_count
        self.assertTrue(any(p < high_water - 1 for p in used))
        eng3.close()

    def test_crash_on_wal_commit_frame(self):
        eng, token, original = self._build_with_reader()
        # crash during the first migration step, targeting the WAL: whichever
        # WAL frame of that transaction is torn loses the whole transaction
        with self.assertRaises(SimulatedCrash):
            eng.migrate_pieces(1, SHORT, crash_after_step=0, crash_target="wal")
        eng.wal.close()
        eng.pager.close()

        eng2 = self.open()
        self.assertEqual(eng2.get(1), LONG)
        self.assertEqual(len(eng2.placement(1)), FRAGS)
        self.assertEqual(eng2.get(1, token), LONG)
        eng2.end_read(token)
        eng2.close()

    def test_torn_heap_tail_is_truncated_on_recovery(self):
        from pageengine.pager import FILE_HDR
        eng, token, _ = self._build_with_reader()
        initial_pages = eng.pager.page_count
        # steps 0 and 1 commit one fresh page each; step 2 is the torn one.
        # The crash fault lands mid-pwrite, so the heap file may contain a
        # partial page or a stale tail that recovery must rewind.
        with self.assertRaises(SimulatedCrash):
            eng.migrate_pieces(1, SHORT, crash_after_step=2)
        committed_pages = initial_pages + 2
        heap = os.path.join(self.path, "engine.heap")
        eng.wal.close()
        eng.pager.close()

        eng2 = self.open()
        # recovery rewinds the authoritative page count to committed images
        # only and truncates any torn tail accordingly
        self.assertEqual(eng2.pager.page_count, committed_pages)
        self.assertEqual(
            os.path.getsize(heap),
            FILE_HDR.size + committed_pages * PAGE_SIZE,
        )
        # every surviving page still parses and the row reassembles
        self.assertEqual(eng2.get(1), LONG)
        self.assertEqual(len(eng2.placement(1)), FRAGS)
        # the next allocation must extend from the rewinded boundary, not the
        # stale torn tail
        before = eng2.pager.page_count
        eng2.put(9, b"T" * PAYLOAD)
        self.assertEqual(eng2.pager.page_count, before + 1)
        self.assertEqual(eng2.get(9), b"T" * PAYLOAD)
        eng2.end_read(token)
        eng2.close()

    def test_garbage_heap_tail_is_discarded_on_recovery(self):
        from pageengine.pager import FILE_HDR
        eng, token, _ = self._build_with_reader()
        good_pages = eng.pager.page_count
        eng.end_read(token)
        eng.close()

        # simulate a torn write: append two garbage pages without any WAL
        heap = os.path.join(self.path, "engine.heap")
        with open(heap, "ab") as f:
            f.write(b"\x7f" * (PAGE_SIZE * 2))
        self.assertEqual(
            os.path.getsize(heap),
            FILE_HDR.size + (good_pages + 2) * PAGE_SIZE,
        )

        eng2 = self.open()
        self.assertEqual(eng2.pager.page_count, good_pages)
        self.assertEqual(
            os.path.getsize(heap),
            FILE_HDR.size + good_pages * PAGE_SIZE,
        )
        self.assertEqual(eng2.get(1), LONG)
        eng2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
