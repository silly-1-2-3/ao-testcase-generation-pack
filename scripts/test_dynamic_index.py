#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证动态索引：加入设备 -> 检索命中 -> 懒删除 -> 检索排除。"""
import sys
sys.path.insert(0, "/home/yehaotian/ao_project")
from retrieval.production.final_pipeline import FinalPipeline

p = FinalPipeline(
    catalog_path="/home/yehaotian/ao_project/retrieval/production/data/catalog.jsonl",
    bge_model="/home/yehaotian/models/BAAI/bge-m3-ft5",
    prompts_path="/home/yehaotian/ao_project/retrieval/production/data/prompts_nov09.json",
    vllm_url="http://127.0.0.1:8000/v1",
    device="cpu",
)

print(f"初始: active={p.active_count} total={len(p.keys)}", flush=True)

# 1. 加入一个带独特指令号的设备
new_device = {"设备类型": "测试专用扭力扳手", "设备单元号": "动态测试台",
              "设备指令号": "apply_torque_DYN_TEST_001", "设备参数": "[]"}
key = p.add_device(new_device)
print(f"加入 key={key}", flush=True)
print(f"加入后: active={p.active_count} total={len(p.keys)}", flush=True)

# 2. 检索应命中新设备
q = {"r": "测试专用扭力扳手 apply_torque_DYN_TEST_001 动态测试台"}
top, scores = p.retrieve(q, topk=5)
print(f"检索 top5 含新设备: {key in top} | top指令号={[k[2] for k in top]}", flush=True)
assert key in top, "新设备应被检索到"

# 3. 懒删除
ok = p.mark_obsolete(key)
print(f"标记过时: {ok} | active={p.active_count}", flush=True)
assert ok, "标记过时应成功"

# 4. 再次检索应排除新设备
top2, _ = p.retrieve(q, topk=5)
print(f"过时后 top5 含新设备: {key in top2} | top指令号={[k[2] for k in top2]}", flush=True)
assert key not in top2, "过时设备应被排除"

# 5. 重新加入（撤销过时）
key2 = p.add_device(new_device)
print(f"重新加入: active={p.active_count} | 过时标记清除={key2 not in p.obsolete}", flush=True)
assert key2 not in p.obsolete, "重新加入应撤销过时标记"

print("\n=== 动态索引验证通过 ===", flush=True)
