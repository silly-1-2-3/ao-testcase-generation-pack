#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3-way eval: v1(bf16+旧格式) vs v2(bf4+pointwise) vs v3(bf16+pointwise) on test.jsonl."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/home/yehaotian/ao_project")
from retrieval.production.final_pipeline import FinalPipeline, SYS_PICK

OLD_SYS_PICK = (
    "你是波音737 AMM设备挑选助手。给定一个操作步骤和一组候选设备，"
    "从候选中挑选出执行该步骤真正需要的设备。"
    "选错的代价远大于少选，没有把握的设备一律不选。"
    "输入中的\"参考执行步骤\"是生成模型的猜测，仅供参考，可能含幻觉（设备单元号/参数/指令号可能错误），"
    "一律以候选目录为准。"
    "只输出JSON：{\"pick\":[候选编号列表]}，编号是整数。"
)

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


def parse_v1(raw, n):
    objs = re.findall(r"\{[^{}]*\}", raw, re.S)
    for o in objs:
        m = re.search(r'"pick"\s*:\s*\[([^\]]*)\]', o)
        if m:
            nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
            return [x for x in nums if 0 <= x < n]
    return []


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

    st = {"v1_exact": 0, "v2_exact": 0, "v3_exact": 0,
          "v1_recall": 0.0, "v2_recall": 0.0, "v3_recall": 0.0,
          "v3_format": 0, "total": 0}
    for k in range(N):
        case_row, step_row, crit_rows, dev_rows, device_list = samples[k]
        gold_ids = [d for d, _, _ in device_list]
        gold_set = set(gold_ids)
        n_crit = len(crit_rows)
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

        raw_v1 = p._chat("picker", [{"role": "system", "content": OLD_SYS_PICK},
                                    {"role": "user", "content": user}], 1.0, 256)
        raw_v2 = p._chat("picker_v2", [{"role": "system", "content": SYS_PICK},
                                       {"role": "user", "content": user}], 1.0, 256)
        raw_v3 = p._chat("picker_v3", [{"role": "system", "content": SYS_PICK},
                                       {"role": "user", "content": user}], 1.0, 256)

        v1_ids = {top10[i][2] for i in parse_v1(raw_v1, len(top10))}
        v2_ids = {top10[i][2] for i, (x, y) in enumerate(p.parse_pick(raw_v2, len(top10))) if x >= 0 and y >= 0}
        vec_v3 = p.parse_pick(raw_v3, len(top10))
        v3_ids = {top10[i][2] for i, (x, y) in enumerate(vec_v3) if x >= 0 and y >= 0}
        v3_format_ok = all(0 <= x < n_crit and y >= 1 for i, (x, y) in enumerate(vec_v3) if x >= 0 and y >= 0)

        st["v1_exact"] += (v1_ids == gold_set)
        st["v2_exact"] += (v2_ids == gold_set)
        st["v3_exact"] += (v3_ids == gold_set)
        st["v1_recall"] += len(v1_ids & gold_set) / len(gold_set) if gold_set else 1.0
        st["v2_recall"] += len(v2_ids & gold_set) / len(gold_set) if gold_set else 1.0
        st["v3_recall"] += len(v3_ids & gold_set) / len(gold_set) if gold_set else 1.0
        st["v3_format"] += v3_format_ok
        st["total"] += 1
        if (k + 1) % 10 == 0:
            print(f"  {k+1}/{N}", flush=True)

    t = max(1, st["total"])
    print("\n=== 3-way 结果 ===", flush=True)
    print(f"steps: {t}", flush=True)
    print(f"v1 (bf16+旧格式)    exact: {st['v1_exact']}/{t} = {st['v1_exact']/t:.3f}", flush=True)
    print(f"v2 (bf4+pointwise)  exact: {st['v2_exact']}/{t} = {st['v2_exact']/t:.3f}", flush=True)
    print(f"v3 (bf16+pointwise) exact: {st['v3_exact']}/{t} = {st['v3_exact']/t:.3f}", flush=True)
    print(f"v1 recall: {st['v1_recall']/t:.3f}", flush=True)
    print(f"v2 recall: {st['v2_recall']/t:.3f}", flush=True)
    print(f"v3 recall: {st['v3_recall']/t:.3f}", flush=True)
    print(f"v3 pointwise 格式合法率: {st['v3_format']/t:.3f}", flush=True)


if __name__ == "__main__":
    main()
