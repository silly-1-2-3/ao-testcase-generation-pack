#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SFT task-6 picker: QLoRA (4-bit) full-length pointwise [[x,y],...] output, with resume."""
import json
import os
import random
import time

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel

MODEL = "/home/yehaotian/models/Qwen/Qwen3.5-9B"
DATA = "/home/yehaotian/picker_train_pointwise.jsonl"
OUT = "/home/yehaotian/models/picker_adapter_v2"
CKPT = OUT + "_ckpt"

EPOCHS = 3.0
LR = 1e-4
BATCH = 1
ACCUM = 16
MAX_LEN = 2048

random.seed(20261122)
torch.manual_seed(20261122)

# 跳过 caching_allocator_warmup：对 QLoRA 按 fp16 全尺寸分配 7.2GB，纯浪费显存
import transformers.modeling_utils as _mu
if hasattr(_mu, "caching_allocator_warmup"):
    _mu.caching_allocator_warmup = lambda *a, **k: None

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
tok.padding_side = "right"
if tok.pad_token_id is None:
    tok.pad_token_id = tok.eos_token_id

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=False,
)
base = AutoModelForImageTextToText.from_pretrained(
    MODEL, quantization_config=bnb, device_map={"": "cuda:0"},
    attn_implementation="sdpa", local_files_only=True)

if os.path.exists(os.path.join(CKPT, "adapter_model.safetensors")):
    model = PeftModel.from_pretrained(base, CKPT, is_trainable=True)
    print(f"[resume] loaded adapter from {CKPT}", flush=True)
else:
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj", "in_proj_qkv", "out_proj"]))
    print("[init] fresh LoRA", flush=True)

model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
model.enable_input_require_grads()
model.train()

rows = [json.loads(l) for l in open(DATA, encoding="utf-8").read().splitlines() if l.strip()]
tokenized = []
for row in rows:
    msgs = row["messages"]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    answer = msgs[-1]["content"]
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    ids = (p_ids + a_ids)[-MAX_LEN:]
    lab = ([-100] * len(p_ids) + a_ids)[-MAX_LEN:]
    tokenized.append({"input_ids": ids, "labels": lab})

print(f"rows={len(tokenized)}", flush=True)
steps = max(1, int(len(tokenized) / (BATCH * ACCUM) * EPOCHS))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)


def collate(rs):
    m = max(len(r["input_ids"]) for r in rs)
    ids = torch.zeros(len(rs), m, dtype=torch.long)
    lab = torch.full((len(rs), m), -100, dtype=torch.long)
    att = torch.zeros(len(rs), m, dtype=torch.long)
    for i, r in enumerate(rs):
        L = len(r["input_ids"])
        ids[i, :L] = torch.tensor(r["input_ids"], dtype=torch.long)
        lab[i, :L] = torch.tensor(r["labels"], dtype=torch.long)
        att[i, :L] = 1
    return ids, lab, att


_step_file = os.path.join(CKPT, "step.txt")
done_steps = 0
if os.path.exists(_step_file):
    try:
        done_steps = int(open(_step_file).read().strip())
    except Exception:
        done_steps = 0
print(f"[resume] done_steps={done_steps}", flush=True)
step = done_steps
n_mb = 0
total_loss = 0.0
t_last = time.time()
while step < steps:
    random.shuffle(tokenized)
    for i in range(0, len(tokenized) - BATCH + 1, BATCH):
        ids, lab, att = collate(tokenized[i:i + BATCH])
        ids, lab, att = ids.to("cuda"), lab.to("cuda"), att.to("cuda")
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        (loss / ACCUM).backward()
        total_loss += float(loss.detach())
        n_mb += 1
        if n_mb % ACCUM == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 5 == 0 or step == 1:
                dt = time.time() - t_last
                t_last = time.time()
                print(f"step={step}/{steps} loss={total_loss/n_mb:.4f} dt={dt:.1f}s", flush=True)
            model.save_pretrained(CKPT)
            with open(_step_file, "w") as _f:
                _f.write(str(step))
            if step >= steps:
                break
    if step >= steps:
        break
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print(f"PICKER SFT COMPLETE -> {OUT}")
