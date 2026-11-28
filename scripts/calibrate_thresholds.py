"""Threshold calibration under the Nemotron embedder (T2).

Subcommands (all numbers in the report come from the JSON these write):

  nn      nearest-neighbour similarity distribution of a LanceDB memory table
          (read-only, numpy; rows normalized first). Used for the BGE backup
          (local) and the Nemotron live corpus (Pascal).
  floors  recall floors on LoCoMo (full) and LongMemEval-S (stratified): for each
          floor value, gold-recall and mean injected count, via the real recall
          path (``build_retriever`` + ``run_eval``, reranker off).
  report  merge the JSONs into the markdown report.

``--selftest`` checks the pure helpers (quantile mapping, recommendation rule).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pathlib
import sys
import tempfile
import time
import typing

import numpy as np

GRID = (0.10, 0.15, 0.20, 0.25, 0.28, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
FLOORS = {
    # field -> (current, how the floor is applied in the eval config)
    "memory.min_similarity": 0.35,
    "memory.min_similarity_broad": 0.28,
    "hooks.prompt_min_similarity": 0.45,
}
SEED = 20261123
RECALL_TOL = 0.005  # absolute gold-recall loss tolerated for a cheaper floor
COUNT_CUT = 0.90  # "cheaper" = at most this share of the current injected count
RECALL_GAIN = 0.01  # absolute gold-recall gain that justifies up to COUNT_GROW
COUNT_GROW = 1.10
CLEAR_SHIFT = 0.05  # |mapped - current| needed to move a dup/supersede threshold


# --------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------
def quantile_map(src: typing.Sequence[float], dst: typing.Sequence[float], t: float):
    """Value in ``dst`` at the same quantile that ``t`` has in ``src``.

    Both samples are reduced to a common quantile grid (linear interpolation), so
    different sample sizes are fine. Returns (q, mapped) where q = F_src(t).
    """
    grid = np.linspace(0.0, 1.0, 1001)
    sq = np.quantile(np.asarray(src, dtype=np.float64), grid)
    dq = np.quantile(np.asarray(dst, dtype=np.float64), grid)
    q = float(np.interp(t, sq, grid))
    return q, float(np.interp(q, grid, dq))


def recommend(rows: dict[str, dict[float, dict]], current: float) -> tuple[float, str]:
    """Pick a floor from per-benchmark {value: {recall, count}} tables.

    Keep ``current`` unless some grid value is better on EVERY benchmark by either
      cheaper: recall >= cur - RECALL_TOL  and count <= COUNT_CUT * cur_count, or
      better:  recall >= cur + RECALL_GAIN and count <= COUNT_GROW * cur_count.
    Among those, the one nearest ``current`` (ties: higher value) wins.
    """
    values = sorted(next(iter(rows.values())))
    ok: list[tuple[float, str]] = []
    for v in values:
        if v == current:
            continue
        kinds = set()
        for tab in rows.values():
            c, x = tab[current], tab[v]
            if x["recall"] >= c["recall"] - RECALL_TOL and (
                x["count"] <= COUNT_CUT * c["count"]
            ):
                kinds.add("cheaper")
            elif x["recall"] >= c["recall"] + RECALL_GAIN and (
                x["count"] <= COUNT_GROW * c["count"]
            ):
                kinds.add("better")
            else:
                kinds.add("no")
        if "no" not in kinds:
            ok.append((v, "+".join(sorted(kinds))))
    if not ok:
        return (
            current,
            "keep: no grid value dominates the current floor on both benchmarks",
        )
    v, why = min(ok, key=lambda p: (abs(p[0] - current), -p[0]))
    return v, f"change ({why} on both benchmarks)"


def selftest() -> None:
    q, m = quantile_map([0.9, 0.95], [0.7, 0.8], 0.92)
    assert abs(m - 0.74) < 1e-9, m
    assert abs(q - 0.4) < 1e-9, q
    # different sample sizes
    _, m2 = quantile_map([0.9, 0.95], [0.7, 0.75, 0.8], 0.92)
    assert abs(m2 - 0.74) < 1e-9, m2
    flat = {v: {"recall": 0.5, "count": 10.0} for v in (0.3, 0.35, 0.4)}
    assert recommend({"a": flat, "b": flat}, 0.35)[0] == 0.35
    cheap = {**flat, 0.4: {"recall": 0.5, "count": 8.0}}
    assert recommend({"a": cheap, "b": cheap}, 0.35)[0] == 0.4
    assert recommend({"a": cheap, "b": flat}, 0.35)[0] == 0.35
    a = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
    nn = nn_max(a)
    assert np.allclose(nn, [0.8, 0.8, 0.6], atol=1e-6), nn
    nn_g = nn_max(a, groups=np.array([0, 0, 1]))
    assert np.allclose(nn_g[:2], [0.8, 0.8]) and np.isnan(nn_g[2]), nn_g
    print("selftest ok")


# --------------------------------------------------------------------------
# nn
# --------------------------------------------------------------------------
def nn_max(x: np.ndarray, groups: np.ndarray | None = None, chunk: int = 1024):
    """Max cosine to any OTHER row (within ``groups`` if given; NaN if alone)."""
    x = np.asarray(x, dtype=np.float32)
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    keys = [None] if groups is None else list(np.unique(groups))
    for k in keys:
        idx = np.arange(n) if groups is None else np.flatnonzero(groups == k)
        if len(idx) < 2:
            continue
        sub = x[idx]
        for s in range(0, len(idx), chunk):
            sims = sub[s : s + chunk] @ sub.T
            r = np.arange(sims.shape[0])
            sims[r, r + s] = -np.inf
            out[idx[s : s + chunk]] = sims.max(axis=1)
    return out


def _quantiles(a: np.ndarray) -> dict[str, float]:
    a = a[~np.isnan(a)]
    qs = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    return {f"{q:g}": float(np.quantile(a, q)) for q in qs}


def cmd_nn(a: argparse.Namespace) -> None:
    import lancedb

    tbl = lancedb.connect(a.lance).open_table(a.table)
    arrow = tbl.to_arrow()
    n = arrow.num_rows
    vcol = arrow.column("vector").combine_chunks()
    vecs = vcol.values.to_numpy(zero_copy_only=False).reshape(n, -1)
    ids = arrow.column("id").to_pylist()
    types = (
        arrow.column("type").to_pylist() if "type" in arrow.column_names else [""] * n
    )
    proj = (
        arrow.column("projectPath").to_pylist()
        if "projectPath" in arrow.column_names
        else [""] * n
    )
    keep = np.array([t != "SYSTEM" for t in types])
    vecs, ids = vecs[keep], [i for i, k in zip(ids, keep, strict=True) if k]
    group_keys = [f"{p}|{t}" for p, t, k in zip(proj, types, keep, strict=True) if k]
    _, gid = np.unique(np.array(group_keys), return_inverse=True)
    nn_any = nn_max(vecs)
    nn_grp = nn_max(vecs, groups=gid)
    res = {
        "source": a.lance,
        "table": a.table,
        "rows_total": n,
        "rows_used": int(keep.sum()),
        "dim": int(vecs.shape[1]),
        "ids_sha": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16],
        "nn_any": nn_any.tolist(),
        "nn_same_project_type": nn_grp.tolist(),
        "quantiles_any": _quantiles(nn_any),
        "quantiles_same_project_type": _quantiles(nn_grp),
    }
    pathlib.Path(a.out).write_text(json.dumps(res))
    print(f"nn rows={res['rows_used']}/{n} dim={res['dim']} -> {a.out}")


# --------------------------------------------------------------------------
# floors
# --------------------------------------------------------------------------
class Embedder:
    """In-process llama-cpp Nemotron embedder with a text cache (recipe above)."""

    def __init__(self, gguf: str, n_ctx: int = 4096) -> None:
        import ctypes

        import llama_cpp

        self._log_cb = llama_cpp.llama_log_callback(lambda *_: None)  # keep alive
        llama_cpp.llama_log_set(self._log_cb, ctypes.c_void_p(0))
        self.llm = llama_cpp.Llama(
            model_path=gguf,
            embedding=True,
            n_ctx=n_ctx,
            n_batch=n_ctx,
            n_ubatch=n_ctx,
            pooling_type=llama_cpp.LLAMA_POOLING_TYPE_MEAN,
            n_gpu_layers=-1,
            verbose=False,
        )
        self.cache: dict[str, list[float]] = {}
        self.n_embedded = 0
        self.seconds = 0.0

    def _emb(self, prefix: str, text: str) -> list[float]:
        key = prefix + text
        v = self.cache.get(key)
        if v is None:
            t0 = time.monotonic()
            raw = np.asarray(
                self.llm.create_embedding(key)["data"][0]["embedding"], dtype=np.float64
            )
            v = (raw / np.linalg.norm(raw)).tolist()
            self.seconds += time.monotonic() - t0
            self.n_embedded += 1
            self.cache[key] = v
        return v

    def doc(self, t: str) -> list[float]:
        return self._emb("passage: ", t)

    def query(self, t: str) -> list[float]:
        return self._emb("query: ", t)


def _measure(ds, retriever, cfg, variants):
    """Run every variant against one built retriever; return per-variant sums."""
    import simba.eval.runner as rn

    out = {}
    for name, (field, value, extra) in variants.items():
        saved = {k: getattr(cfg, k) for k in (field, *extra)}
        setattr(cfg, field, value)
        for k, v in extra.items():
            setattr(cfg, k, v)
        rep = rn.run_eval(ds, retriever, ks=(10,), keep_top=10_000)
        for k, v in saved.items():
            setattr(cfg, k, v)
        gold = {c.id: set(c.relevant_ids) for c in ds.cases}
        broad = {c.id: _is_broad(c.query, cfg) for c in ds.cases}
        rec, cnt, nb = [], [], 0
        for pc in rep.per_case:
            g = gold[pc.case_id]
            if not g:
                continue
            rec.append(len(g & set(pc.ranked)) / len(g))
            cnt.append(len(pc.ranked))
            nb += broad[pc.case_id]
        out[name] = (sum(rec), sum(cnt), len(rec), nb)
    return out


def _is_broad(query: str, cfg) -> bool:
    import simba.memory.intent as intent

    return bool(cfg.intent_aware) and intent.classify(query) == "broad"


def _variants() -> dict[str, tuple[str, float, dict]]:
    v: dict[str, tuple[str, float, dict]] = {}
    for g in GRID:
        v[f"memory.min_similarity@{g}"] = ("min_similarity", g, {})
        v[f"memory.min_similarity_broad@{g}"] = ("min_similarity_broad", g, {})
        # hook floor: explicit floor, intent-aware planning bypassed (explicit mode)
        v[f"hooks.prompt_min_similarity@{g}"] = (
            "min_similarity",
            g,
            {"intent_aware": False},
        )
    return v


def run_bench(name, datasets, emb, cfg, variants, log):
    import simba.eval.recall_adapter as ra

    agg: dict[str, list[float]] = {k: [0.0, 0.0, 0.0, 0.0] for k in variants}
    t0 = time.monotonic()
    for i, d in enumerate(datasets, 1):
        with tempfile.TemporaryDirectory(prefix="calib-") as td:
            r = ra.build_retriever(
                d, cfg, embed_doc=emb.doc, embed_query=emb.query, data_dir=td
            )
            for k, (sr, sc, n, nb) in _measure(d, r, cfg, variants).items():
                for j, x in enumerate((sr, sc, n, nb)):
                    agg[k][j] += x
        if i % 5 == 0 or i == len(datasets):
            log(f"  {name} {i}/{len(datasets)} {time.monotonic() - t0:.0f}s "
                f"embedded={emb.n_embedded}")  # fmt: skip
    return {
        k: {
            "recall": a[0] / a[2],
            "count": a[1] / a[2],
            "cases": int(a[2]),
            "broad_cases": int(a[3]),
        }
        for k, a in agg.items()
    }


def cmd_floors(a: argparse.Namespace) -> None:
    import simba.eval.benchmarks.locomo as lc
    import simba.eval.benchmarks.longmemeval as lm
    import simba.eval.embedders.benchmarks as bm
    import simba.memory.config as mc

    data = pathlib.Path(a.data_dir)
    emb = Embedder(str(data / "model" / "Nemotron-3-Embed-1B-BF16.Q8_0.gguf"))
    cfg = mc.load_config()
    cfg.llm_rerank_enabled = False
    snapshot = json.loads(json.dumps(dataclasses.asdict(cfg), default=str))
    variants = _variants()
    log = lambda s: print(s, flush=True)  # noqa: E731
    res: dict[str, typing.Any] = {
        "config": {
            k: snapshot[k]
            for k in (
                "min_similarity",
                "min_similarity_broad",
                "intent_aware",
                "max_results",
                "max_results_broad",
                "hybrid_enabled",
                "llm_rerank_enabled",
                "embed_n_ctx",
                "embed_doc_prefix",
                "embed_query_prefix",
            )
            if k in snapshot
        },
        "grid": list(GRID),
        "seed": SEED,
    }

    lo = lc.load_locomo(data / "datasets" / "locomo" / "locomo10.json")
    res["locomo"] = {
        "datasets": len(lo),
        "results": run_bench("locomo", lo, emb, cfg, variants, log),
    }

    full = lm.load_longmemeval(
        data / "datasets" / "longmemeval" / "longmemeval_s_cleaned.json"
    )
    n = a.lme_n
    sample = bm.stratified_sample(full, n, SEED)
    # Time budget: probe the first question's corpus, extrapolate over unique docs.
    probe = sample[0]
    t0 = time.monotonic()
    for m in probe.corpus:
        emb.doc(m.content)
    per_doc = (time.monotonic() - t0) / max(1, len(probe.corpus))
    uniq = {m.content for d in sample for m in d.corpus}
    est_min = per_doc * len(uniq) / 60
    res["lme_probe"] = {
        "per_doc_s": per_doc,
        "unique_docs_150": len(uniq),
        "est_embed_min_at_n": est_min,
        "budget_min": a.lme_budget_min,
    }
    if est_min > a.lme_budget_min and n > 60:
        n = 60
        sample = bm.stratified_sample(full, n, SEED)
        log(f"LME estimate {est_min:.0f} min > budget; cutting to {n} questions")
    res["lme"] = {
        "n_questions": len(sample),
        "of": len(full),
        "cut_for_time": n != a.lme_n,
        "results": run_bench("lme", sample, emb, cfg, variants, log),
    }
    res["embed"] = {"texts": emb.n_embedded, "seconds": emb.seconds}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
    log(f"floors -> {a.out}")


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _tab(res: dict, bench: str, field: str) -> dict[float, dict]:
    r = res[bench]["results"]
    return {g: r[f"{field}@{g}"] for g in res["grid"]}


def _clean(x: list[float]) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return a[~np.isnan(a)]


def cmd_report(a: argparse.Namespace) -> None:
    fl = json.loads(pathlib.Path(a.floors).read_text())
    bge = json.loads(pathlib.Path(a.nn_bge).read_text())
    nem = json.loads(pathlib.Path(a.nn_nem).read_text())
    lines: list[str] = ["# Threshold calibration under Nemotron (2026-11-28)", ""]
    lines += [
        "Generated by `scripts/calibrate_thresholds.py report`; every number below is "
        "computed from the run JSONs.",
        "",
        f"Effective eval config: `{json.dumps(fl['config'])}`.",
        f"LoCoMo: {fl['locomo']['datasets']} conversations, "
        f"{next(iter(fl['locomo']['results'].values()))['cases']} cases with gold. "
        f"LongMemEval-S: {fl['lme']['n_questions']} of {fl['lme']['of']} questions "
        f"(stratified, seed {fl['seed']}); "
        + (
            "**cut from 150 to 60 requested (stratified rounding gives "
            f"{fl['lme']['n_questions']}) because the embed estimate "
            f"({fl['lme_probe']['est_embed_min_at_n']:.0f} min) exceeded the "
            f"{fl['lme_probe']['budget_min']:g} min budget.**"
            if fl["lme"]["cut_for_time"]
            else "not cut."
        ),
        "",
        "Gold-recall = mean over cases of |gold in injected| / |gold|; injected = ids "
        "returned by the real recall path (reranker off). `broad` counts cases the "
        "intent classifier routes to the broad floor.",
        "",
        "## Decision rules",
        "",
        f"- Floors: keep the current value unless a grid value, on BOTH benchmarks, "
        f"has gold-recall >= current - {RECALL_TOL} with injected count <= "
        f"{COUNT_CUT} x current (cheaper), or gold-recall >= current + {RECALL_GAIN} "
        f"with count <= {COUNT_GROW} x current (better). Nearest such value to the "
        "current one wins.",
        f"- Duplicate/supersede: map the current value to Nemotron by matching the "
        f"nearest-neighbour similarity quantile on the live corpus; move only if "
        f"|mapped - current| >= {CLEAR_SHIFT}.",
        "",
    ]
    rec_rows: list[tuple[str, float, float, str]] = []
    for field, cur in FLOORS.items():
        lines += [f"## {field} (current {cur})", ""]
        lines += [
            "| floor | LoCoMo recall | LoCoMo injected | LME recall | LME injected |",
            "|---|---|---|---|---|",
        ]
        tabs = {b: _tab(fl, b, field) for b in ("locomo", "lme")}
        for g in fl["grid"]:
            mark = " (current)" if g == cur else ""
            lines.append(
                f"| {g:.2f}{mark} | {tabs['locomo'][g]['recall']:.4f} | "
                f"{tabs['locomo'][g]['count']:.2f} | {tabs['lme'][g]['recall']:.4f} | "
                f"{tabs['lme'][g]['count']:.2f} |"
            )
        nb = {b: tabs[b][cur]["broad_cases"] for b in tabs}
        v, why = recommend(tabs, cur)
        c0, c1 = ({b: tabs[b][x] for b in tabs} for x in (cur, v))
        ev = (
            f"{why}; at {cur}: LoCoMo R={c0['locomo']['recall']:.4f} "
            f"N={c0['locomo']['count']:.2f}, LME R={c0['lme']['recall']:.4f} "
            f"N={c0['lme']['count']:.2f}"
        )
        if v != cur:
            ev += (
                f"; at {v}: LoCoMo R={c1['locomo']['recall']:.4f} "
                f"N={c1['locomo']['count']:.2f}, LME R={c1['lme']['recall']:.4f} "
                f"N={c1['lme']['count']:.2f}"
            )
        if field.endswith("broad"):
            ev += f"; broad-routed cases: LoCoMo {nb['locomo']}, LME {nb['lme']}"
        lines += ["", ev, ""]
        rec_rows.append((field, cur, v, ev))

    lines += ["## Nearest-neighbour similarity quantiles (live corpus)", ""]
    lines += [
        f"BGE backup `{bge['table']}`: {bge['rows_used']} rows used of "
        f"{bge['rows_total']} ({bge['dim']}-d); ids sha {bge['ids_sha']}. "
        f"Nemotron `{nem['table']}`: {nem['rows_used']} of {nem['rows_total']} "
        f"({nem['dim']}-d); ids sha {nem['ids_sha']}"
        + (
            " (same id set)."
            if bge["ids_sha"] == nem["ids_sha"]
            else " (id sets differ)."
        ),
        "",
        "SYSTEM rows excluded (find_duplicates skips them). `any` = nearest other row "
        "anywhere (the duplicate check); `same` = nearest within the same "
        "projectPath+type (the supersede candidate filter).",
        "",
        "| q | BGE any | Nemotron any | BGE same | Nemotron same |",
        "|---|---|---|---|---|",
    ]
    for q in bge["quantiles_any"]:
        lines.append(
            f"| {q} | {bge['quantiles_any'][q]:.4f} | {nem['quantiles_any'][q]:.4f} | "
            f"{bge['quantiles_same_project_type'][q]:.4f} | "
            f"{nem['quantiles_same_project_type'][q]:.4f} |"
        )
    lines += ["", "## Duplicate / supersede mapping", ""]
    lines += [
        "| field | current | share NN >= current (BGE) | share NN >= current "
        "(Nemotron) | mapped (any) | mapped (same project+type) |",
        "|---|---|---|---|---|---|",
    ]
    for field, cur, key in (
        ("memory.duplicate_threshold", 0.92, "nn_any"),
        ("memory.supersede_threshold", 0.85, "nn_same_project_type"),
    ):
        qa, ma = quantile_map(_clean(bge["nn_any"]), _clean(nem["nn_any"]), cur)
        qs, ms = quantile_map(
            _clean(bge["nn_same_project_type"]),
            _clean(nem["nn_same_project_type"]),
            cur,
        )
        q = qa if key == "nn_any" else qs
        nem_arr = _clean(nem["nn_any" if key == "nn_any" else key])
        nem_share = float((nem_arr >= cur).mean())
        lines.append(
            f"| {field} | {cur} | {1 - q:.4f} | {nem_share:.4f} | {ma:.4f} | {ms:.4f} |"
        )
        mapped = ma if key == "nn_any" else ms
        rec = cur if abs(mapped - cur) < CLEAR_SHIFT else round(mapped, 2)
        why = (
            f"mapped {mapped:.4f} vs current {cur}; "
            + ("shift below threshold: keep" if rec == cur else "clear shift: change")
            + f"; share of rows with NN>=current: BGE {1 - q:.4f}, Nemotron "
            + f"{nem_share:.4f}"
        )
        rec_rows.append((field, cur, rec, why))
    lines += [
        "",
        "The mapped value is the Nemotron NN similarity with the same share of rows at "
        "or above it as the current threshold has under BGE. The two tables hold "
        "different row sets (see ids sha), so this is a distribution match, not a "
        "paired comparison, and it preserves the old hit RATE, not its precision.",
        "",
        "## Reading the floor tables",
        "",
        f"- One LME question = {100 / fl['lme']['n_questions']:.2f} points of "
        f"gold-recall on average (59 datasets, one case each); one LoCoMo case = "
        f"{100 / next(iter(fl['locomo']['results'].values()))['cases']:.3f} points.",
        "- Injected count is flat across floors: the keyword arm is not floored and "
        "fills the result cap, so the floor changes WHICH ids are injected, not how "
        "many. Same-operating-point is therefore judged on gold-recall at equal "
        "count.",
        "- LME has 60-requested questions, so its curve is noisier than LoCoMo's; "
        "treat differences of a few points as weak evidence.",
        "",
        "## Recommended defaults",
        "",
        "| field | current | recommended | evidence |",
        "|---|---|---|---|",
    ]
    for field, cur, rec, ev in rec_rows:
        lines.append(f"| {field} | {cur} | {rec} | {ev} |")
    pathlib.Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"report -> {a.out}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selftest", action="store_true")
    sub = p.add_subparsers(dest="cmd")
    n = sub.add_parser("nn")
    n.add_argument("--lance", required=True)
    n.add_argument("--table", required=True)
    n.add_argument("--out", required=True)
    f = sub.add_parser("floors")
    f.add_argument("--data-dir", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--lme-n", type=int, default=150)
    f.add_argument("--lme-budget-min", type=float, default=20.0)
    r = sub.add_parser("report")
    r.add_argument("--floors", required=True)
    r.add_argument("--nn-bge", required=True)
    r.add_argument("--nn-nem", required=True)
    r.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.selftest:
        selftest()
    elif a.cmd == "nn":
        cmd_nn(a)
    elif a.cmd == "floors":
        cmd_floors(a)
    elif a.cmd == "report":
        cmd_report(a)
    else:
        p.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
