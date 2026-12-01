#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""判据关联准确率：v3 (bf16 pointwise) 对选中的设备，x 是否挂到正确的 gold 判据下."""
import json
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

    N = min(60, len(samples))
    print(f"total: {len(samples)}, running {N}", flush=True)

    stats = {
        "picked_in_gold": 0,      # 选中的设备里属于 gold 的个数
        "picked_crit_correct": 0,  # 上述里判据 x 挂对的个数
        "device_exact": 0,        # 选对设备集合（exact）
        "full_exact": 0,          # 选对设备 + 每个判据都挂对
        "total": 0,
    }
    for k in range(N):
        case_row, step_row, crit_rows, dev_rows, device_list = samples[k]
        id2crit = {d: x for d, x, y in device_list}   # gold 判据下标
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

        raw_v3 = p._chat("picker_v3", [{"role": "system", "content": SYS_PICK},
                                       {"role": "user", "content": user}], 1.0, 256)
        vec_v3 = p.parse_pick(raw_v3, len(top10))
        picked = [(top10[i][2], x) for i, (x, y) in enumerate(vec_v3) if x >= 0 and y >= 0]
        picked_ids = {d for d, _ in picked}

        # 判据关联：对选中的 gold 设备，x 是否 == gold 判据
        for d, x in picked:
            if d in gold_set:
                stats["picked_in_gold"] += 1
                if id2crit.get(d) == x:
                    stats["picked_crit_correct"] += 1

        # 完整正确：选对设备集合 + 每个 gold 设备的判据都挂对
        dev_exact = (picked_ids == gold_set)
        stats["device_exact"] += dev_exact
        if dev_exact:
            all_crit_ok = all(id2crit.get(d) == x for d, x in picked)
            stats["full_exact"] += all_crit_ok
        stats["total"] += 1
        if (k + 1) % 10 == 0:
            print(f"  {k+1}/{N}", flush=True)

    t = max(1, stats["total"])
    print("\n=== v3 (bf16 pointwise) 判据关联 ===", flush=True)
    print(f"steps: {t}", flush=True)
    print(f"选中的 gold 设备数: {stats['picked_in_gold']}", flush=True)
    print(f"其中判据挂对的: {stats['picked_crit_correct']}", flush=True)
    print(f"判据关联准确率(选对的设备里): "
          f"{stats['picked_crit_correct']}/{stats['picked_in_gold']} = "
          f"{stats['picked_crit_correct']/max(1,stats['picked_in_gold']):.3f}", flush=True)
    print(f"\n选对设备集合(exact): {stats['device_exact']}/{t} = {stats['device_exact']/t:.3f}", flush=True)
    print(f"选对设备 + 判据全挂对(full): {stats['full_exact']}/{t} = {stats['full_exact']/t:.3f}", flush=True)


if __name__ == "__main__":
    main()
