#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Final device pipeline (research best): route query gen -> bge-m3-ft5 max-dense -> LLM picker.

Three stages, mirroring FINAL_REPORT.md:
  ① 4 路 route query（Qwen3.5-9B：s0/s4t8 走 base，rl_s0t8/rl_s2t8 走 RL 适配器）
  ② bge-m3-ft5 dense（4 字段索引，无 train_contexts）→ 每路 top-100 → max-dense → top-10
  ③ picker（Qwen3.5-9B + picker_adapter_v1）→ {"pick":[编号]}
"""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

FIELDS = ("设备类型", "设备单元号", "设备指令号", "设备参数")
ROUTES = [
    ("s0", 0, 0.0, None),
    ("s4t8", 4, 0.8, None),
    ("rl_s0t8", 0, 0.8, "rl_route"),
    ("rl_s2t8", 2, 0.8, "rl_route"),
]
PROTOCOL = (
    "只输出一个JSON对象，格式为 {\"need_device\":true,\"query\":\"检索文本\"}。"
    "确实不需要设备时 need_device 为 false、query 为空字符串。"
    "不输出推理、Markdown或任何额外字段。"
)
SYS_PICK = (
    "你是波音737 AMM设备挑选助手。给定一个操作步骤和一组候选设备，"
    "从候选中挑选出执行该步骤真正需要的设备，并标明每台设备挂在哪条判据下。"
    "选错的代价远大于少选，没有把握的设备一律不选。"
    "输入中的\"参考执行步骤\"是生成模型的猜测，仅供参考，可能含幻觉（设备单元号/参数/指令号可能错误），"
    "一律以候选目录为准。"
    "输出一个与候选等长的JSON数组，每个元素是[判据下标,顺序]；"
    "未选中的候选填[-1,-1]，判据下标从0开始，顺序从1开始。"
    "只输出JSON：{\"pick\":[[判据下标,顺序],...]}。"
)


class FinalPipeline:
    def __init__(
        self,
        catalog_path: str,
        bge_model: str,
        prompts_path: str,
        vllm_url: str = "http://127.0.0.1:8000/v1",
        device: str = "cpu",
        max_seq_len: int = 512,
    ) -> None:
        import jieba  # noqa: F401 - keep import side-effect
        from sentence_transformers import SentenceTransformer

        self.prompts = json.loads(Path(prompts_path).read_text(encoding="utf-8"))
        self.catalog_path = Path(catalog_path)
        self.dynamic_path = self.catalog_path.with_name(
            self.catalog_path.stem + ".dynamic" + self.catalog_path.suffix
        )
        self.obsolete_path = self.catalog_path.with_name(
            self.catalog_path.stem + ".obsolete" + self.catalog_path.suffix
        )
        self.obsolete: set[tuple[str, ...]] = set()

        self.records = [
            json.loads(line)
            for line in self.catalog_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # 动态新增的设备（加入）追加在静态语料之后
        if self.dynamic_path.is_file():
            self.records += [
                json.loads(line)
                for line in self.dynamic_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        # 懒删除：标记为过时的设备 key（json 数组形式，逐行）
        if self.obsolete_path.is_file():
            for line in self.obsolete_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        self.obsolete.add(tuple(json.loads(line)))
                    except Exception:
                        pass

        self.devices = [r["device"] for r in self.records]
        self.keys = [self.ident(r["device"]) for r in self.records]
        # 4-field clean index, no train_contexts (leak-free)
        self.texts = [
            " ".join(str(r["device"].get(k, "")).strip() for k in FIELDS)
            for r in self.records
        ]
        self.encoder = SentenceTransformer(bge_model, device=device)
        self.encoder.max_seq_length = max_seq_len
        self.vecs = self.encoder.encode(
            self.texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
        )
        self.vllm_url = vllm_url.rstrip("/")
        # 动态索引的并发保护：vecs/keys/records/obsolete 一起更新时保持一致快照
        self._lock = threading.Lock()

    @staticmethod
    def ident(d: dict[str, Any]) -> tuple[str, ...]:
        return tuple(str(d.get(k, "")).strip() for k in FIELDS)

    def add_device(self, device: dict[str, Any]) -> tuple[str, ...]:
        """动态加入一个设备：编码 + 追加索引 + 持久化到 .dynamic 文件。

        若 key 之前被标记过时，则撤销过时标记（重新启用）。
        编码（慢）在锁外做；索引变更（快）在锁内做，保证与 retrieve 一致。
        """
        key = self.ident(device)
        text = " ".join(str(device.get(k, "")).strip() for k in FIELDS)
        v = self.encoder.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
        with self._lock:
            self.obsolete.discard(key)
            if key in self.keys:
                return key
            self.vecs = np.vstack([self.vecs, v])
            self.keys.append(key)
            self.texts.append(text)
            self.devices.append(device)
            self.records.append({"device": device})
        with self.dynamic_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"device": device}, ensure_ascii=False) + "\n")
        return key

    def mark_obsolete(self, key: tuple[str, ...]) -> bool:
        """懒删除：标记一个设备过时（不在索引里删除向量，检索时跳过）+ 持久化到 .obsolete 文件。"""
        with self._lock:
            if key not in self.keys or key in self.obsolete:
                return False
            self.obsolete.add(key)
        with self.obsolete_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(list(key), ensure_ascii=False) + "\n")
        return True

    @property
    def active_count(self) -> int:
        """当前有效（未过时）的设备数。"""
        return sum(1 for k in self.keys if k not in self.obsolete)

    @staticmethod
    def extract_query(raw: str) -> str:
        try:
            obj = json.loads(raw)
            return obj.get("query", "") if obj.get("need_device", True) else ""
        except Exception:
            m = re.search(r'"query"\s*:\s*"(.*)"\s*\}', raw, re.S)
            return m.group(1) if m else ""

    @staticmethod
    def parse_pick(raw: str, n: int) -> list[tuple[int, int]]:
        """解析全长 pointwise 输出 {"pick":[[判据下标,顺序],...]} → 长度 n 的 [(x,y),...]"""
        def _norm(vec):
            out = []
            for e in vec:
                if isinstance(e, (list, tuple)) and len(e) >= 2:
                    try:
                        out.append((int(e[0]), int(e[1])))
                    except (ValueError, TypeError):
                        out.append((-1, -1))
                else:
                    out.append((-1, -1))
            return (out + [(-1, -1)] * n)[:n]
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("pick"), list):
                return _norm(obj["pick"])
        except Exception:
            pass
        objs = re.findall(r"\{[^{}]*\}", raw, re.S)
        for o in objs:
            m = re.search(r'"pick"\s*:\s*\[(.*)\]', o)
            if m:
                pairs = re.findall(r"\[([^\[\]]*)\]", m.group(1))
                out = []
                for p in pairs:
                    nums = [int(x) for x in re.findall(r"-?\d+", p)]
                    out.append((nums[0], nums[1]) if len(nums) >= 2 else (-1, -1))
                return (out + [(-1, -1)] * n)[:n]
        return [(-1, -1)] * n

    def _chat(self, model: str, messages: list[dict], temperature: float, max_tokens: int = 1024) -> str:
        import httpx
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r = httpx.post(f"{self.vllm_url}/chat/completions", json=payload, timeout=600)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def route_queries(self, context: Any) -> dict[str, str]:
        def _one(route):
            name, style, temp, adapter = route
            model = adapter or "qwen35-base"
            messages = [
                {"role": "system", "content": self.prompts[style] + PROTOCOL},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ]
            raw = self._chat(model, messages, temp)
            return name, self.extract_query(raw)

        with ThreadPoolExecutor(max_workers=len(ROUTES)) as ex:
            return dict(ex.map(_one, ROUTES))

    def retrieve(self, queries: dict[str, str], topk: int = 10) -> tuple[list[tuple[str, ...]], list[float]]:
        # 取索引的一致快照（锁内），编码与点积（慢）在锁外做
        with self._lock:
            vecs = self.vecs
            keys = list(self.keys)
            obsolete = set(self.obsolete)
        best: dict[tuple[str, ...], float] = {}
        for _, q in queries.items():
            if not q:
                continue
            v = self.encoder.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
            dense = vecs @ v
            # 扩大候选窗口以补偿被跳过的过时项
            for idx in np.argsort(-dense, kind="stable")[:200]:
                key = keys[int(idx)]
                if key in obsolete:
                    continue
                best[key] = max(best.get(key, -1e9), float(dense[idx]))
        order = sorted(best, key=lambda k: -best[k])
        top_keys = order[:topk]
        return top_keys, [best[k] for k in top_keys]

    def pick(self, context: Any, top10: list[tuple[str, ...]]) -> tuple[list[tuple[str, ...]], list[tuple[int, int]], list[dict], str]:
        cands = []
        for pos, key in enumerate(top10):
            idx = self.keys.index(key)
            d = self.records[idx]["device"]
            cands.append({
                "编号": pos,
                "设备类型": d.get("设备类型", ""),
                "设备单元号": d.get("设备单元号", ""),
                "设备指令号": d.get("设备指令号", ""),
                "设备参数": d.get("设备参数", ""),
            })
        user = json.dumps({"步骤": context, "候选": cands}, ensure_ascii=False)
        raw = self._chat(
            "picker_v3",
            [{"role": "system", "content": SYS_PICK}, {"role": "user", "content": user}],
            1.0,
            256,
        )
        vec = self.parse_pick(raw, len(top10))
        picked_pos = [(i, x, y) for i, (x, y) in enumerate(vec) if x >= 0 and y >= 0]
        picked_keys = [top10[i] for i, x, y in picked_pos]
        picked_xy = [(x, y) for i, x, y in picked_pos]
        return picked_keys, picked_xy, cands, raw

    def run(self, context: Any) -> dict[str, Any]:
        queries = self.route_queries(context)
        top10, top10_scores = self.retrieve(queries, topk=10)
        picked, picked_xy, cands, raw = self.pick(context, top10)
        # resolve picked keys back to full device dicts
        picked_devices = []
        for key in picked:
            idx = self.keys.index(key)
            picked_devices.append(self.records[idx]["device"])
        return {
            "queries": queries,
            "top10": top10,
            "top10_scores": top10_scores,
            "picked_keys": picked,
            "picked_xy": picked_xy,
            "picked_devices": picked_devices,
            "candidates": cands,
            "picker_raw": raw,
        }

    # --- integration with the generated AO table (web server) ---
    STEP_FIELDS = ("说明", "操作内容", "操作对象", "操作目的", "注意事项", "多判据组合条件", "是否同时发送")
    CRITERION_FIELDS = ("判据描述", "判据类型", "判据范围", "左值", "右值", "单位", "操作类型")

    @classmethod
    def step_to_context(
        cls,
        case_row: dict[str, Any],
        step_row: dict[str, Any],
        criterion_rows: list[dict[str, Any]],
        device_rows: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        ctx = {
            "用例": {
                "说明": case_row.get("说明", ""),
                "注意事项": case_row.get("注意事项", ""),
            },
            "步骤": {k: step_row.get(k, "") for k in cls.STEP_FIELDS},
            "判据": [
                {k: c.get(k, "") for k in cls.CRITERION_FIELDS}
                for c in criterion_rows
            ],
        }
        if device_rows:
            ctx["参考执行步骤"] = [
                {k: d.get(k, "") for k in FIELDS}
                for d in device_rows
            ]
        return ctx

    def annotate_rows(self, rows: list[dict]) -> list[dict[str, Any]]:
        case_row: dict[str, Any] = {}
        for r in rows:
            if isinstance(r, dict) and str(r.get("步骤层级", "")).strip() in ("用例",):
                case_row = r
                break
        results: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            level = str(row.get("步骤层级", "")).strip()
            if level != "步骤":
                continue
            criteria: list[dict[str, Any]] = []
            device_steps: list[dict[str, Any]] = []
            for j in range(idx + 1, len(rows)):
                nxt = rows[j]
                if not isinstance(nxt, dict):
                    continue
                nxt_level = str(nxt.get("步骤层级", "")).strip()
                if nxt_level == "判据":
                    criteria.append(nxt)
                elif nxt_level == "执行步骤":
                    device_steps.append(nxt)
                elif nxt_level in ("步骤", "用例"):
                    break
            context = self.step_to_context(case_row, row, criteria, device_steps)
            out = self.run(context)
            top10_keys = out["top10"]
            top10_scores = out["top10_scores"]
            picked_keys = list(out["picked_keys"])
            picked_xy = list(out["picked_xy"])
            xy_map = dict(zip(picked_keys, picked_xy))
            # order candidates: picker-selected first, then the rest by dense score
            ordered = picked_keys + [k for k in top10_keys if k not in picked_keys]
            score_map = dict(zip(top10_keys, top10_scores))
            candidates: list[dict[str, Any]] = []
            for pos, key in enumerate(ordered):
                dev = dict(zip(FIELDS, key))
                score = score_map.get(key)
                xy = xy_map.get(key, (-1, -1))
                candidates.append({
                    **dev,
                    "设备指令主键": "|".join(str(x) for x in key),
                    "设备指令功能说明": "",
                    "rank": pos + 1,
                    "bm25_rank": None,
                    "bge_rank": pos + 1,
                    "bge_score": round(score, 4) if score is not None else None,
                    "bge_margin_to_second": None,
                    "picked": key in picked_keys,
                    "判据下标": xy[0],
                    "顺序": xy[1],
                })
            results.append({
                "row_index": idx,
                "query": "；".join(q for q in out["queries"].values() if q),
                "original": {k: row.get(k, "") for k in FIELDS},
                "decision": (
                    "picked"
                    if picked_keys
                    else ("review_unknown_identifier" if top10_keys else "no_candidate")
                ),
                "candidates": candidates,
                "queries": out["queries"],
                "top10": [dict(zip(FIELDS, k)) for k in top10_keys],
                "picked": out["picked_devices"],
                "picked_xy": picked_xy,
                "picker_raw": out["picker_raw"],
            })
        return results

    @staticmethod
    def backfill_rows(rows: list[dict], row_index: int, device: dict[str, Any],
                      criterion_index: int | None = None) -> dict[str, Any]:
        """Write the picked device under the criterion of the step at row_index.

        Prefer the picker's criterion_index (0-based into the step's 判据 list).
        Falls back to the old rule (first 录值/选值 criterion, else last) when
        criterion_index is None or out of range.  Sets that criterion's
        "是否使用设备" to "是".

        If the generation model already emitted an 执行步骤 row (its own guess),
        REPLACE that row's device fields instead of adding a duplicate; the picker's
        catalog device corrects the hallucinated 单元号/参数/指令号.
        """
        criteria_idx: list[int] = []
        device_idx: list[int] = []
        for j in range(row_index + 1, len(rows)):
            r = rows[j]
            if not isinstance(r, dict):
                continue
            lvl = str(r.get("步骤层级", "")).strip()
            if lvl == "判据":
                criteria_idx.append(j)
            elif lvl == "执行步骤":
                device_idx.append(j)
            elif lvl in ("步骤", "用例"):
                break

        device_row = {
            "步骤层级": "执行步骤",
            "设备类型": device.get("设备类型", ""),
            "设备单元号": device.get("设备单元号", ""),
            "设备指令号": device.get("设备指令号", ""),
            "设备参数": device.get("设备参数", ""),
            "判据关联标志": "",
        }
        # picker 的判据下标 → target criterion；否则规则化兜底
        if criterion_index is not None and 0 <= criterion_index < len(criteria_idx):
            target = criteria_idx[criterion_index]
        else:
            measure_idx = [
                j for j in criteria_idx
                if str(rows[j].get("操作类型", "")).strip() in ("录值", "选值")
            ]
            target = (
                measure_idx[0]
                if measure_idx
                else (criteria_idx[-1] if criteria_idx else None)
            )
        if target is not None:
            rows[target]["是否使用设备"] = "是"

        # Replace the generation model's own 执行步骤 guess in place.
        if device_idx:
            rows[device_idx[0]].update(device_row)
            return {
                "replaced_at": device_idx[0],
                "target_criterion_index": target,
                "device": device_row,
            }

        if target is not None:
            rows.insert(target + 1, device_row)
        else:
            rows.insert(row_index + 1, device_row)
        return {
            "inserted_at": (target + 1) if target is not None else (row_index + 1),
            "target_criterion_index": target,
            "device": device_row,
        }


    @staticmethod
    def backfill_rows_multi(rows: list[dict], row_index: int,
                            picked_devices: list[dict[str, Any]],
                            picked_xy: list[tuple[int, int]]) -> dict[str, Any]:
        """Replace the step's 执行步骤 rows with the picker's devices under their 判据."""
        criteria_idx: list[int] = []
        device_idx: list[int] = []
        for j in range(row_index + 1, len(rows)):
            r = rows[j]
            if not isinstance(r, dict):
                continue
            lvl = str(r.get("步骤层级", "")).strip()
            if lvl == "判据":
                criteria_idx.append(j)
            elif lvl == "执行步骤":
                device_idx.append(j)
            elif lvl in ("步骤", "用例"):
                break

        for j in reversed(device_idx):
            rows.pop(j)

        def _make(d):
            return {
                "步骤层级": "执行步骤",
                "设备类型": d.get("设备类型", ""),
                "设备单元号": d.get("设备单元号", ""),
                "设备指令号": d.get("设备指令号", ""),
                "设备参数": d.get("设备参数", ""),
                "判据关联标志": "",
            }

        order = sorted(
            range(len(picked_devices)),
            key=lambda i: (picked_xy[i][0], picked_xy[i][1]),
            reverse=True,
        )
        inserted = 0
        for i in order:
            device = picked_devices[i]
            x, y = picked_xy[i]
            if 0 <= x < len(criteria_idx):
                target = criteria_idx[x]
                rows[target]["是否使用设备"] = "是"
                rows.insert(target + 1, _make(device))
            else:
                rows.insert(row_index + 1, _make(device))
            inserted += 1
        return {"inserted": inserted}


if __name__ == "__main__":
    import sys
    p = FinalPipeline(
        catalog_path=sys.argv[1],
        bge_model=sys.argv[2],
        prompts_path=sys.argv[3],
        vllm_url=sys.argv[4] if len(sys.argv) > 4 else "http://127.0.0.1:8000/v1",
        device="cpu",
    )
    sample = json.loads(sys.stdin.read())
    out = p.run(sample["context"])
    print(json.dumps({
        "queries": out["queries"],
        "top10": [dict(zip(FIELDS, k)) for k in out["top10"]],
        "picked": out["picked_devices"],
        "gold": sample.get("gold"),
        "picker_raw": out["picker_raw"],
    }, ensure_ascii=False, indent=2))
