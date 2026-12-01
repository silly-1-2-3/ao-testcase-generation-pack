#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-shot pointwise on bf16 (picker): 原版 adapter 直接用 pointwise 提示词，看能否输出 [[x,y],...]."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/home/yehaotian/ao_project")
from retrieval.production.final_pipeline import FinalPipeline, SYS_PICK

CRIT_FIELDS = ("判据描述", "判据类型", "判据范围", "左值", "右值", "单位", "操作类型")


def annotate_step(rec, step_index):
    step_no = 0
    in_step = False
    criteria, device_list, cur_crit, grank = [], [], -1, 0
    for row in rec.get("rows", []):
        if not isinstance(row, dict):
            continue
        lvl = str(row.get("步骤层级", "")).strip()
        if lvl == "步骤":
            step_no += 1
            if step_no == step_index:
                in_step = True
                criteria, device_list, cur_crit, grank = [], [], -1, 0
            elif in_step:
                break
        elif in_step:
            if lvl == "判据":
                cur_crit += 1
                criteria.append({k: row.get(k, "") for k in CRIT_FIELDS})
            elif lvl == "执行步骤":
                d = str(row.get("设备指令号", "")).strip()
                if d:
                    grank += 1
                    device_list.append((d, cur_crit, grank))
    return criteria, device_list


def main():
    p = FinalPipeline(
        catalog_path="/home/yehaotian/ao_project/retrieval/production/data/catalog.jsonl",
        bge_model="/home/yehaotian/models/BAAI/bge-m3-ft5",
        prompts_path="/home/yehaotian/ao_project/retrieval/production/data/prompts_nov09.json",
        vllm_url="http://127.0.0.1:8000/v1",
        device="cpu",
    )
    test = [json.loads(l) for l in open("/home/yehaotian/ao_project/data/test.jsonl", encoding="utf-8-sig") if l.strip()]

    samples = []
    for rec in test:
        rows = [r for r in rec.get("rows", []) if isinstance(r, dict)]
        case_row = next((r for r in rows if str(r.get("步骤层级", "")).strip() == "用例"), {})
        n_steps = sum(1 for r in rows if str(r.get("步骤层级", "")).strip() == "步骤")
        for si in range(1, n_steps + 1):
            criteria, device_list = annotate_step(rec, si)
            if not device_list:
                continue
            cnt = 0
            step_row = None
            crit_rows, dev_rows = [], []
            in_step = False
            for r in rows:
                lvl = str(r.get("步骤层级", "")).strip()
                if lvl == "步骤":
                    cnt += 1
                    if cnt == si:
                        step_row = r
                        in_step = True
                    elif in_step:
                        break
                elif in_step and lvl == "判据":
                    crit_rows.append(r)
                elif in_step and lvl == "执行步骤":
                    dev_rows.append(r)
            samples.append((case_row, step_row, crit_rows, dev_rows, device_list))

    N = min(40, len(samples))
    print(f"total: {len(samples)}, running {N}", flush=True)

    stats = {"exact": 0, "recall": 0.0, "format_ok": 0, "total": 0}
    for k in range(N):
        case_row, step_row, crit_rows, dev_rows, device_list = samples[k]
        gold_ids = [d for d, _, _ in device_list]
        gold_set = set(gold_ids)
        context = p.step_to_context(case_row, step_row, crit_rows, dev_rows)
        queries = p.route_queries(context)
        top10, scores = p.retrieve(queries, topk=10)
        if not top10:
            continue
        cands = []
        for pos, key in enumerate(top10):
            idx = p.keys.index(key)
            d = p.records[idx]["device"]
            cands.append({"编号": pos, "设备类型": d.get("设备类型", ""), "设备单元号": d.get("设备单元号", ""),
                          "设备指令号": d.get("设备指令号", ""), "设备参数": d.get("设备参数", "")})
        user = json.dumps({"步骤": context, "候选": cands}, ensure_ascii=False)

        # 原版 bf16 adapter + pointwise 提示词（零样本）
        raw = p._chat("picker", [{"role": "system", "content": SYS_PICK},
                                 {"role": "user", "content": user}], 1.0, 256)
        vec = p.parse_pick(raw, len(top10))
        # 格式检查：是否输出合法的全长 pointwise（有非 -1 的选中项，且 x/y 合法）
        picked = [(i, x, y) for i, (x, y) in enumerate(vec) if x >= 0 and y >= 0]
        n_crit = len(crit_rows)
        format_ok = all(0 <= x < n_crit and y >= 1 for i, x, y in picked)
        ids = {top10[i][2] for i, x, y in picked}
        stats["exact"] += (ids == gold_set)
        stats["recall"] += len(ids & gold_set) / len(gold_set) if gold_set else 1.0
        stats["format_ok"] += format_ok
        stats["total"] += 1
        if (k + 1) % 10 == 0:
            print(f"  {k+1}/{N}", flush=True)

    t = max(1, stats["total"])
    print("\n=== 零样本 pointwise (bf16 原版 adapter) ===", flush=True)
    print(f"steps: {t}", flush=True)
    print(f"exact: {stats['exact']}/{t} = {stats['exact']/t:.3f}", flush=True)
    print(f"recall: {stats['recall']/t:.3f}", flush=True)
    print(f"pointwise 格式合法率: {stats['format_ok']/t:.3f}", flush=True)


if __name__ == "__main__":
    main()
