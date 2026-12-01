#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, "/home/yehaotian/ao_project")
from retrieval.production.final_pipeline import FinalPipeline

# 1. parse_pick
print("=== parse_pick ===")
raw = '{"pick": [[-1,-1],[0,1],[1,2],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1],[-1,-1]]}'
vec = FinalPipeline.parse_pick(raw, 10)
print("vec:", vec)
assert vec[1] == (0, 1) and vec[2] == (1, 2) and vec[0] == (-1, -1), "parse fail"
print("OK: picked at pos1->(0,1), pos2->(1,2)")

# 2. backfill_rows_multi
print("\n=== backfill_rows_multi ===")
rows = [
    {"步骤层级": "用例", "说明": "case"},
    {"步骤层级": "步骤", "说明": "step", "操作内容": "测力"},
    {"步骤层级": "判据", "判据描述": "初始移动测力", "操作类型": "录值"},
    {"步骤层级": "判据", "判据描述": "脚蹬3.60测力", "操作类型": "录值"},
    {"步骤层级": "执行步骤", "设备指令号": "fake_guess"},  # 生成模型的猜测，要替换
]
picked_devices = [
    {"设备类型": "测力计", "设备单元号": "驾驶盘", "设备指令号": "measure_force", "设备参数": "[]"},
    {"设备类型": "测力计", "设备单元号": "驾驶盘", "设备指令号": "measure_force_at_travel", "设备参数": "[\"3.60\"]"},
]
picked_xy = [(0, 1), (1, 2)]
res = FinalPipeline.backfill_rows_multi(rows, 1, picked_devices, picked_xy)
print("result:", res)
for r in rows:
    print("  ", r.get("步骤层级"), "|", r.get("判据描述", "") or r.get("设备指令号", ""), "| 用设备:", r.get("是否使用设备", ""))

# 验证
dev_rows = [r for r in rows if r.get("步骤层级") == "执行步骤"]
assert len(dev_rows) == 2, "should have 2 执行步骤 rows"
assert dev_rows[0]["设备指令号"] == "measure_force"
assert dev_rows[1]["设备指令号"] == "measure_force_at_travel"
# 判据0 (初始移动测力) 的 是否使用设备 = 是，且 measure_force 紧跟其后
crit0 = next(i for i, r in enumerate(rows) if r.get("判据描述") == "初始移动测力")
assert rows[crit0]["是否使用设备"] == "是"
assert rows[crit0 + 1]["设备指令号"] == "measure_force"
crit1 = next(i for i, r in enumerate(rows) if r.get("判据描述") == "脚蹬3.60测力")
assert rows[crit1]["是否使用设备"] == "是"
assert rows[crit1 + 1]["设备指令号"] == "measure_force_at_travel"
print("\nOK: 两个设备分别挂到判据0和判据1下，顺序正确")
