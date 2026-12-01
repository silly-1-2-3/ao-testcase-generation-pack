#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build task-6 picker SFT data: full-length pointwise [[判据下标, 顺序], ...] (fixed)."""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/yehaotian/ao_project")
CATALOG = ROOT / "retrieval/production/data/catalog.jsonl"
BGE = "/home/yehaotian/models/BAAI/bge-m3-ft5"
TRAIN_FILES = [ROOT / "data/train.jsonl", ROOT / "data/test.jsonl", ROOT / "data/eval.jsonl"]
ROUTES = ["/home/yehaotian/train_routes_top4.json", "/home/yehaotian/train_routes_top4_part2.json"]
OUT = "/home/yehaotian/picker_train_pointwise.jsonl"

F = ("设备类型", "设备单元号", "设备指令号", "设备参数")
TOP4 = ["s0", "rl_s2t8", "rl_s0t8", "s4t8"]

SYS = ("你是波音737 AMM设备挑选助手。给定一个操作步骤和一组候选设备，"
       "从候选中挑选出执行该步骤真正需要的设备，并标明每台设备挂在哪条判据下。"
       "输出一个与候选等长的JSON数组，每个元素是[判据下标,顺序]；"
       "未选中的候选填[-1,-1]，判据下标从0开始，顺序从1开始。")


def ident(d):
    return tuple(str(d.get(k, "").strip()) for k in F)


def step_device_xy(rec, gold_ids):
    """在 rec 里找 执行步骤 指令号集合 == gold_ids 的 step，返回 {指令号: (判据下标, 全局顺序)}."""
    best = None
    cur = None
    for row in rec.get("rows", []):
        lvl = str(row.get("步骤层级", "")).strip()
        if lvl == "步骤":
            cur = []
        elif cur is not None and lvl in ("判据", "执行步骤"):
            cur.append((lvl, row))
        # step 边界：遇到下一个"步骤"时结算当前 step
        if lvl == "步骤" and cur is not None and len(cur) > 0 and any(x[0] == "执行步骤" for x in cur):
            # 结算上一个 step（在遇到新的"步骤"前）
            pass
    # 上面逻辑复杂，直接重写：先把 rows 按 step 切块
    steps = []
    cur = []
    for row in rec.get("rows", []):
        lvl = str(row.get("步骤层级", "")).strip()
        if lvl == "步骤":
            if cur:
                steps.append(cur)
            cur = []
        elif lvl in ("判据", "执行步骤"):
            cur.append((lvl, row))
    if cur:
        steps.append(cur)

    for step_rows in steps:
        devs = [str(r.get("设备指令号", "")).strip() for _, r in step_rows if _ == "执行步骤"]
        if set(devs) == set(gold_ids):
            # 重建 {指令号: (判据下标, 全局顺序)}
            crit_idx = -1
            global_rank = 0
            mapping = {}
            for lvl, r in step_rows:
                if lvl == "判据":
                    crit_idx += 1
                elif lvl == "执行步骤":
                    d = str(r.get("设备指令号", "")).strip()
                    if d:
                        global_rank += 1
                        mapping[d] = (crit_idx, global_rank)
            return mapping
    return None


def main():
    t0 = time.time()
    from sentence_transformers import SentenceTransformer
    records = [json.loads(l) for l in open(CATALOG, encoding="utf-8") if l.strip()]
    keys = [ident(r["device"]) for r in records]
    key2idx = {k: i for i, k in enumerate(keys)}
    texts = [" ".join(str(r["device"].get(k, "")).strip() for k in F) for r in records]
    bi = SentenceTransformer(BGE, device="cpu")
    bi.max_seq_length = 512
    vecs = bi.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    print(f"[1/3] catalog={len(records)} encoded ({time.time()-t0:.0f}s)", flush=True)

    train = {}
    for p in TRAIN_FILES:
        for l in open(p, encoding="utf-8-sig"):
            if not l.strip():
                continue
            r = json.loads(l)
            train[str(r.get("id"))] = r
    print(f"[2/3] reference loaded {len(train)} records ({time.time()-t0:.0f}s)", flush=True)

    items = []
    for p in ROUTES:
        items += json.load(open(p, encoding="utf-8"))["items"]
    print(f"[3/3] route items={len(items)}", flush=True)

    rows = []
    covered = 0
    skip = {"no_rec": 0, "no_step": 0, "not_in_top10": 0}
    for i, it in enumerate(items):
        _, rid, _ = it["id"].split(":")
        rec = train.get(rid)
        if rec is None:
            skip["no_rec"] += 1
            continue
        gold_ids = [str(g.get("设备指令号", "")).strip() for g in it["gold"]]
        mapping = step_device_xy(rec, gold_ids)
        if mapping is None:
            skip["no_step"] += 1
            continue

        # bge 检索 top-10
        best = {}
        for r in TOP4:
            q = it["queries"].get(r, "")
            if not q:
                continue
            v = bi.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
            d = vecs @ v
            for j in np.argsort(-d, kind="stable")[:100]:
                best[keys[j]] = max(best.get(keys[j], -1e9), float(d[j]))
        top10 = sorted(best, key=lambda k: -best[k])[:10]
        gold_set = {ident(g) for g in it["gold"]}
        if not all(g in top10 for g in gold_set):
            skip["not_in_top10"] += 1
            continue

        cands, vec = [], []
        for p, k in enumerate(top10):
            d = records[key2idx[k]]["device"]
            cands.append({"编号": p, "设备类型": d["设备类型"], "设备单元号": d["设备单元号"],
                          "设备指令号": d["设备指令号"], "设备参数": d["设备参数"]})
            if k in gold_set:
                x, y = mapping.get(d["设备指令号"], (-1, -1))
                vec.append([x, y])
            else:
                vec.append([-1, -1])
        user = json.dumps({"步骤": it["context"], "候选": cands}, ensure_ascii=False)
        assistant = json.dumps({"pick": vec}, ensure_ascii=False)
        rows.append(json.dumps({"messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]}, ensure_ascii=False))
        covered += 1
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(items)} covered={covered} ({time.time()-t0:.0f}s)", flush=True)

    Path(OUT).write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"DONE: {len(rows)} examples; skip={skip}; total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
