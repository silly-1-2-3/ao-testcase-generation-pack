#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Full eval: bf4 (picker_v2) vs original (picker) on test.jsonl."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/home/yehaotian/ao_project")
from retrieval.production.final_pipeline import FinalPipeline, FIELDS, SYS_PICK

OLD_SYS_PICK = (
    "你是波音737 AMM设备挑选助手。给定一个操作步骤和一组候选设备，"
    "从候选中挑选出执行该步骤真正需要的设备。"
    "选错的代价远大于少选，没有把握的设备一律不选。"
    "输入中的\"参考执行步骤\"是生成模型的猜测，仅供参考，可能含幻觉（设备单元号/参数/指令号可能错误），"
    "一律以候选目录为准。"
    "只输出JSON：{\"pick\":[候选编号列表]}，编号是整数。"
)

CRIT_FIELDS = ("判据描述", "判据类型", "判据范围", "左值", "右值", "单位", "操作类型")


def split_steps(rec):
    """返回 [(case_row, step_row, crit_rows, dev_rows)] 只含有执行步骤的 step"""
    rows = [r for r in rec.get("rows", []) if isinstance(r, dict)]
    case_row = next((r for r in rows if str(r.get("步骤层级", "")).strip() == "用例"), {})
    out = []
    cur = None
    for r in rows:
        lvl = str(r.get("步骤层级", "")).strip()
        if lvl == "步骤":
            cur = [r, [], []]  # step_row, crit_rows, dev_rows
            out.append(cur)
        elif cur is not None and lvl == "判据":
            cur[1].append(r)
        elif cur is not None and lvl == "执行步骤":
            cur[2].append(r)
    return [(case_row, c[0], c[1], c[2]) for c in out if c[2]]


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
        samples += split_steps(rec)
    print(f"total steps with device: {len(samples)}", flush=True)

    stats = {"v1_exact": 0, "v2_exact": 0, "v1_recall": 0.0, "v2_recall": 0.0,
             "v2_xy_exact": 0.0, "agree": 0, "total": 0}
    N = min(60, len(samples))
    for k, (case_row, step_row, crit_rows, dev_rows) in enumerate(samples[:N]):
        gold_ids = [str(d.get("设备指令号", "")).strip() for d in dev_rows]
        gold_set = set(gold_ids)
        # gold 判据关联：交错重建（判据→执行步骤紧跟）
        # 先拿到 step 在 rec 里的原始行顺序，这里退化为：按 crit_rows 下标 + dev 计数近似
        # 更可靠：用 dev_rows 在原始 rows 里的顺序 + 前面最近的判据
        # 简化：gold 判据下标 = 该执行步骤前紧邻的判据下标（按 split_steps 已分开，需原始交错）
        # 用 rec 重扫：
        # 为简单，这里对 dev 判据关联不做全量验证，只统计 v2 输出的 x 是否在 [0, 判据数) 内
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

        picks_v1 = parse_v1(raw_v1, len(top10))
        vec_v2 = p.parse_pick(raw_v2, len(top10))
        picks_v2 = [i for i, (x, y) in enumerate(vec_v2) if x >= 0 and y >= 0]

        v1_ids = {top10[i][2] for i in picks_v1}
        v2_ids = {top10[i][2] for i in picks_v2}
        stats["v1_exact"] += (v1_ids == gold_set)
        stats["v2_exact"] += (v2_ids == gold_set)
        stats["v1_recall"] += len(v1_ids & gold_set) / len(gold_set) if gold_set else 1.0
        stats["v2_recall"] += len(v2_ids & gold_set) / len(gold_set) if gold_set else 1.0
        # v2 判据下标合法性（在 [0, n_crit) 内）
        ok_xy = all((0 <= x < n_crit and y >= 1) for i, (x, y) in enumerate(vec_v2) if x >= 0 and y >= 0)
        stats["v2_xy_exact"] += 1.0 if ok_xy else 0.0
        stats["agree"] += (v1_ids == v2_ids)
        stats["total"] += 1
        if (k + 1) % 10 == 0:
            print(f"  {k+1}/{N}", flush=True)

    t = max(1, stats["total"])
    print("\n=== 结果 ===", flush=True)
    print(f"steps: {t}", flush=True)
    print(f"v1 exact(原版): {stats['v1_exact']}/{t} = {stats['v1_exact']/t:.3f}", flush=True)
    print(f"v2 exact(bf4):  {stats['v2_exact']}/{t} = {stats['v2_exact']/t:.3f}", flush=True)
    print(f"v1 recall: {stats['v1_recall']/t:.3f}", flush=True)
    print(f"v2 recall: {stats['v2_recall']/t:.3f}", flush=True)
    print(f"v2 判据下标合法率: {stats['v2_xy_exact']/t:.3f}", flush=True)
    print(f"v1==v2 一致: {stats['agree']}/{t} = {stats['agree']/t:.3f}", flush=True)


if __name__ == "__main__":
    main()
