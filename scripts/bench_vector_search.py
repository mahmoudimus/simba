"""Bench: LanceDB flat search vs the resident VectorCache.

Usage: bench_vector_search.py LANCE_DIR [--queries 200] [--limit 15]

Queries are the stored vectors of the first N rows (a re-embedded memory is
its own stored vector). Reports per-query p50/p95 latency, peak RSS for each
path (each measured in a fresh subprocess), and id-order agreement. Read-only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import resource
import statistics
import subprocess
import sys
import threading
import time

import numpy as np
import pyarrow.compute as pc


def _rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == "darwin" else r / 1024


def _cur_rss_mb() -> float:
    """Current (not peak) RSS in MB: /proc on Linux, libproc on macOS."""
    if sys.platform == "darwin":
        import ctypes
        import os

        buf = (ctypes.c_uint64 * 24)()  # struct proc_taskinfo is 96 bytes
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        lib.proc_pidinfo(os.getpid(), 4, 0, buf, ctypes.sizeof(buf))
        return buf[1] / (1024 * 1024)  # pti_resident_size
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096 / (1024 * 1024)


class _Sampler(threading.Thread):
    """Samples current RSS every 10 ms so transient peaks are caught."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak = 0.0
        self._stop_evt = threading.Event()

    def run(self) -> None:
        while not self._stop_evt.is_set():
            self.peak = max(self.peak, _cur_rss_mb())
            time.sleep(0.01)

    def stop(self) -> float:
        self._stop_evt.set()
        self.join()
        return self.peak


def _pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, round(p * (len(s) - 1)))]


async def _run(
    path: str, mode: str, nq: int, limit: int, track: bool, conc: int = 1
) -> dict:
    import lancedb

    import simba.memory.vector_db as vdb

    db = await lancedb.connect_async(path)
    t = await db.open_table("memories")
    arrow = await t.query().select(["id", "vector"]).to_arrow()
    # stable query set regardless of fragment order (updates reorder rows)
    arrow = arrow.take(pc.sort_indices(arrow.column("id")))[:nq]
    qs = [
        np.asarray(v, dtype=np.float32).tolist()
        for v in arrow.column("vector").to_pylist()
    ]
    use_cache = mode == "cache"
    load_s = 0.0
    if use_cache:
        import simba.memory.vector_cache as vc

        t0 = time.perf_counter()
        await vc.cache_for(t).refresh(t)
        load_s = time.perf_counter() - t0
    lat, ids = [], []
    reloads = 0
    if use_cache:
        import simba.memory.vector_cache as vc

        orig = vc.VectorCache.refresh

        async def counting(self, *a, **k):
            nonlocal reloads
            r = await orig(self, *a, **k)
            reloads += bool(r)
            return r

        vc.VectorCache.refresh = counting
    sampler = _Sampler()
    sampler.start()

    async def one(q):
        t0 = time.perf_counter()
        res = await vdb.search_memories(t, q, 0.0, limit, use_cache=use_cache)
        lat.append((time.perf_counter() - t0) * 1000)
        return [m["id"] for m in res]

    if conc > 1:
        for r in range(25):  # rounds of `conc` concurrent searches
            batch = [qs[(r * conc + j) % len(qs)] for j in range(conc)]
            got = await asyncio.gather(*(one(q) for q in batch))
            ids.extend(got)
            if track:
                await vdb.update_access_tracking(t, sorted({i for g in got for i in g}))
    else:
        for q in qs:
            ids.append(await one(q))
            if track:  # realistic: routes.py updates access stats after recall
                await vdb.update_access_tracking(t, ids[-1])
    sampled_peak = sampler.stop()
    import gc

    gc.collect()
    return {
        "mode": mode,
        "p50_ms": statistics.median(lat),
        "p95_ms": _pct(lat, 0.95),
        "peak_rss_mb": _rss_mb(),
        "sampled_peak_mb": sampled_peak,
        "end_rss_mb": _cur_rss_mb(),
        "load_s": load_s,
        "reloads": reloads,
        "ids": ids,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument(
        "--track",
        action="store_true",
        help="update_access_tracking after each query (WRITES; use a copy)",
    )
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--child", choices=["flat", "cache"])
    a = ap.parse_args()
    if a.child:
        print(
            json.dumps(
                asyncio.run(
                    _run(a.path, a.child, a.queries, a.limit, a.track, a.concurrency)
                )
            )
        )
        return
    out = {}
    for mode in ("flat", "cache"):
        p = subprocess.run(
            [sys.executable, __file__, a.path, "--child", mode,
             "--queries", str(a.queries), "--limit", str(a.limit)]
            + (["--track"] if a.track else [])
            + ["--concurrency", str(a.concurrency)],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        out[mode] = json.loads(p.stdout.strip().splitlines()[-1])
    f, c = out["flat"], out["cache"]
    same = sum(x == y for x, y in zip(f["ids"], c["ids"], strict=True))
    n = len(f["ids"])
    for m in (f, c):
        print(
            f"{m['mode']:5s} p50={m['p50_ms']:.2f}ms p95={m['p95_ms']:.2f}ms "
            f"peak_rss={m['peak_rss_mb']:.0f}MB load={m['load_s']:.2f}s "
            f"reloads={m['reloads']} sampled_peak={m['sampled_peak_mb']:.0f}MB "
            f"end_rss={m['end_rss_mb']:.0f}MB"
        )
    print(f"id-order agreement: {same}/{n} = {same / n:.4f}")


if __name__ == "__main__":
    main()
