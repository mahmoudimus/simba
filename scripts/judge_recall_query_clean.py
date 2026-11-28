"""Blinded A/B of raw vs cleaned recall queries (simba.hooks.recall_query.clean).

  prepare --data DIR --out blind.json   (embeds; writes blind.json + blind.key.json)
  score --blind blind.json --key blind.key.json --judgments j.json --report R.md
  --selftest

Judgments file: {"<item id>": {"<memory id>": 0|1, ...}, ...}, judged against the
CLEANED text. The key file maps A/B to raw/clean per item; do not open it before
judging.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

import numpy as np

SEED = 7
TOPK = 5
RESAMPLES = 2000
MAX_CHARS = 12000


def _embed_all(model_path: str, texts: list[str]) -> np.ndarray:
    import llama_cpp

    llm = llama_cpp.Llama(
        model_path=model_path,
        embedding=True,
        n_ctx=4096,
        n_batch=4096,
        n_ubatch=4096,
        pooling_type=llama_cpp.LLAMA_POOLING_TYPE_MEAN,
        n_gpu_layers=-1,
        verbose=False,
    )
    out = []
    for t in texts:
        v = np.asarray(
            llm.create_embedding("query: " + t[:MAX_CHARS])["data"][0]["embedding"],
            dtype=np.float32,
        )
        out.append(v / (np.linalg.norm(v) or 1.0))
    return np.stack(out)


def _load_memories(path: str) -> tuple[list[str], dict[str, str], np.ndarray]:
    import lancedb

    t = lancedb.connect(path).open_table("memories")
    cols = [c for c in t.schema.names]
    rows = t.search().select(cols).limit(t.count_rows() + 1).to_list()
    ids = [r["id"] for r in rows]
    text = {r["id"]: r.get("content") or "" for r in rows}
    mat = np.asarray([r["vector"] for r in rows], dtype=np.float32)
    return ids, text, mat


def assign(n: int, seed: int = SEED) -> list[bool]:
    """True where A is raw (and B clean), seeded."""
    rng = random.Random(seed)
    return [rng.random() < 0.5 for _ in range(n)]


def prepare(data: str, out: str) -> None:
    from simba.hooks.recall_query import clean

    d = pathlib.Path(data)
    samples = json.loads((d / "samples.json").read_text())
    items, skipped = [], {}
    for kind, lst in samples.items():
        skipped[kind] = 0
        for i, s in enumerate(lst):
            c = clean(s["text"])
            if not c:
                skipped[kind] += 1
                continue
            items.append(
                {"id": f"{kind}-{i}", "kind": kind, "raw": s["text"], "clean": c}
            )
    model = str(next((d / "model").glob("*.gguf")))
    raw_v = _embed_all(model, [it["raw"] for it in items])
    cln_v = _embed_all(model, [it["clean"] for it in items])
    ids, text, mat = _load_memories(str(d / "memory" / "memories.lance"))
    flags = assign(len(items))
    blind, key = [], []
    for it, rv, cv, a_raw in zip(items, raw_v, cln_v, flags, strict=True):
        top = {}
        for name, v in (("raw", rv), ("clean", cv)):
            idx = np.argsort(-(mat @ v))[:TOPK]
            top[name] = [ids[j] for j in idx]
        a, b = ("raw", "clean") if a_raw else ("clean", "raw")
        blind.append(
            {
                "id": it["id"],
                "query": it["clean"][:1500],
                "A": [{"id": m, "content": text[m][:600]} for m in top[a]],
                "B": [{"id": m, "content": text[m][:600]} for m in top[b]],
            }
        )
        key.append({"id": it["id"], "kind": it["kind"], "A": a, "B": b})
    o = pathlib.Path(out)
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps({"items": blind, "skipped": skipped}, indent=1))
    o.with_suffix(".key.json").write_text(json.dumps(key))
    print(f"items={len(items)} skipped={skipped} -> {o}")


def bootstrap_ci(diffs: list[float]) -> tuple[float, float, float]:
    rng = random.Random(SEED)
    n = len(diffs)
    means = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(RESAMPLES)
    )
    return (
        sum(diffs) / n,
        means[int(0.025 * RESAMPLES)],
        means[int(0.975 * RESAMPLES) - 1],
    )


def unblind(blind: dict, key: list[dict], judgments: dict) -> list[dict]:
    kmap = {k["id"]: k for k in key}
    rows = []
    for it in blind["items"]:
        j = judgments.get(it["id"])
        if j is None:
            continue
        k = kmap[it["id"]]
        r = {"id": it["id"], "kind": k["kind"]}
        for lab in ("A", "B"):
            r[k[lab]] = sum(int(j.get(m["id"], 0)) for m in it[lab])
        rows.append(r)
    return rows


def report(rows: list[dict], skipped: dict, subset: str) -> str:
    n = len(rows)
    raw = [r["raw"] for r in rows]
    cln = [r["clean"] for r in rows]
    diffs = [c - r for c, r in zip(cln, raw, strict=True)]
    mean, lo, hi = bootstrap_ci(diffs)
    verdict = "enable" if lo > 0 else "keep-off"
    per_kind = {
        k: [r for r in rows if r["kind"] == k]
        for k in sorted({r["kind"] for r in rows})
    }
    lines = [
        "# Recall query clean: blinded A/B",
        "",
        f"n judged items: {n}. {subset}",
        "Skipped (empty after clean): "
        + ", ".join(f"{k}={v}" for k, v in skipped.items()),
        f"Mean relevant per query (top-{TOPK}): raw={sum(raw) / n:.3f} "
        f"clean={sum(cln) / n:.3f}",
        f"Paired difference clean-raw: mean={mean:.3f}, 95% bootstrap CI "
        f"[{lo:.3f}, {hi:.3f}] ({RESAMPLES} resamples, seed {SEED})",
    ]
    for k, rs in per_kind.items():
        lines.append(
            f"- {k}: n={len(rs)} raw={sum(r['raw'] for r in rs) / len(rs):.3f} "
            f"clean={sum(r['clean'] for r in rs) / len(rs):.3f}"
        )
    lines += [
        "",
        "Decision rule: enable only if the CI lower bound > 0.",
        f"Verdict: {verdict}",
    ]
    return "\n".join(lines) + "\n"


def score(blind_p: str, key_p: str, judg_p: str, report_p: str) -> None:
    blind = json.loads(pathlib.Path(blind_p).read_text())
    key = json.loads(pathlib.Path(key_p).read_text())
    judg = json.loads(pathlib.Path(judg_p).read_text())
    rows = unblind(blind, key, judg)
    subset = (
        f"Judged {len(rows)} of {len(blind['items'])} items."
        if len(rows) < len(blind["items"])
        else "All items judged."
    )
    text = report(rows, blind["skipped"], subset)
    pathlib.Path(report_p).write_text(text)
    print(text)


def selftest() -> None:
    blind = {
        "items": [
            {"id": "t0", "A": [{"id": "m1"}], "B": [{"id": "m2"}]},
            {"id": "t1", "A": [{"id": "m1"}], "B": [{"id": "m2"}]},
        ],
        "skipped": {"prompt": 0},
    }
    key = [
        {"id": "t0", "kind": "prompt", "A": "raw", "B": "clean"},
        {"id": "t1", "kind": "prompt", "A": "clean", "B": "raw"},
    ]
    rows = unblind(blind, key, {"t0": {"m1": 1, "m2": 0}, "t1": {"m1": 1, "m2": 0}})
    assert rows[0]["raw"] == 1 and rows[0]["clean"] == 0, rows
    assert rows[1]["clean"] == 1 and rows[1]["raw"] == 0, rows
    a = assign(1000)
    assert a == assign(1000) and 400 < sum(a) < 600
    m, lo, hi = bootstrap_ci([1.0] * 10)
    assert m == lo == hi == 1.0
    assert "Verdict: enable" in report(
        [{"id": str(i), "kind": "prompt", "raw": 0, "clean": 1} for i in range(5)],
        {"prompt": 0},
        "",
    )
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("prepare")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--blind", required=True)
    s.add_argument("--key", required=True)
    s.add_argument("--judgments", required=True)
    s.add_argument("--report", required=True)
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.cmd == "prepare":
        prepare(a.data, a.out)
    elif a.cmd == "score":
        score(a.blind, a.key, a.judgments, a.report)
    else:
        ap.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
