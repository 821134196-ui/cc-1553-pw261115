"""Demonstration: full-row rewrite vs piecewise fragment migration.

Shows the two trade-offs the engine is designed to measure:
  * full rewrite -> larger peak footprint, fewer code paths
  * piecewise    -> bounded footprint, extra relocation reads, hybrid rows

Run:
    python3 -I demo/compare_strategies.py
"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pageengine import StorageEngine, SimulatedCrash

PAGE_SIZE = 128
PAYLOAD = PAGE_SIZE - 4 - 8            # 116 usable bytes per fragment
FRAGS = 8
LONG = bytes((i % 251 for i in range(PAYLOAD * FRAGS)))
SHORT = LONG[: PAYLOAD * 4]            # shrink from 8 to 4 fragments


def fresh_dir():
    return tempfile.mkdtemp(prefix="pgdemo-")


def line(label, value):
    print(f"  {label:<34}{value}")


def main():
    # ---- strategy A: full rewrite -----------------------------------------
    d = fresh_dir()
    try:
        eng = StorageEngine(os.path.join(d, "a"), page_size=PAGE_SIZE)
        eng.put(1, LONG)
        before = eng.pager.page_count
        eng.reset_counters()
        m = eng.put(1, SHORT)
        print("strategy A: full row rewrite")
        line("pages before update", before)
        line("pages after update (file high-water)", eng.pager.page_count)
        line("one-shot new pages materialized",
             eng.pager.page_count - before)
        line("page high-water during the single txn",
             eng.pager.page_count)
        line("extra relocation page reads", m["extra_reads"])
        line("peak heap bytes", m["peak_bytes"])
        line("value correct after rewrite", eng.get(1) == SHORT)
        eng.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)

    # ---- strategy B: piecewise migration -----------------------------------
    d = fresh_dir()
    try:
        eng = StorageEngine(os.path.join(d, "b"), page_size=PAGE_SIZE)
        eng.put(1, LONG)
        before = eng.pager.page_count
        eng.reset_counters()
        m = eng.migrate_pieces(1, SHORT)
        print("\nstrategy B: piecewise fragment migration")
        line("pages before update", before)
        line("pages after update (file high-water)", eng.pager.page_count)
        line("new pages per committed step", "1 (one fragment at a time)")
        line("committed migration steps", len(m["steps"]))
        line("page high-water after each step",
             ", ".join(str(s["page_count"]) for s in m["steps"]))
        line("extra relocation page reads", m["extra_reads"])
        line("peak heap bytes", m["peak_bytes"])
        line("value correct after migration", eng.get(1) == SHORT)
        eng.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)

    # ---- reader pin: old mapping survives a rewrite ------------------------
    d = fresh_dir()
    try:
        eng = StorageEngine(os.path.join(d, "c"), page_size=PAGE_SIZE)
        eng.put(1, LONG)
        token = eng.begin_read()
        eng.put(1, SHORT)
        print("\nsnapshot reader pinned during rewrite")
        line("pinned reader still sees old value", eng.get(1, token) == LONG)
        line("new readers see new value", eng.get(1) == SHORT)
        pinned = [r for r in eng.reclaimable() if not r["eligible"]]
        line("pages withheld from reclamation", len(pinned))
        eng.end_read(token)
        line("reclaimable after reader exits", len(eng.reclaimable()) == 0)
        eng.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)

    # ---- crash halfway through migration ------------------------------------
    d = fresh_dir()
    try:
        path = os.path.join(d, "d")
        eng = StorageEngine(path, page_size=PAGE_SIZE)
        eng.put(1, LONG)
        token = eng.begin_read()
        try:
            eng.migrate_pieces(1, SHORT, crash_after_step=2)
        except SimulatedCrash:
            pass
        eng.wal.close()
        eng.pager.close()

        recovered = StorageEngine(path, page_size=PAGE_SIZE)
        print("\ncrash during migration step 2, then recovery")
        line("row intact (rollback to committed steps)",
             recovered.get(1) == LONG)
        line("fragments after recovery", len(recovered.placement(1)))
        line("reader pin survived restart",
             token.name in recovered.readers)
        line("pinned snapshot still reads old value",
             recovered.get(1, token) == LONG)
        recovered.close()
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
