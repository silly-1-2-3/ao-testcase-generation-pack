# picker pointwise（task-6）脚本

把设备 picker 从「变长 `{"pick":[...]}`」升级为「全长 pointwise + 判据关联 `[[x,y],...]`」
（x=判据下标、y=全局顺序、未选 `[-1,-1]`），并替代规则化回填。

## Python

| 脚本 | 作用 |
|---|---|
| `build_picker_pointwise.py` | 造训练数据：route query（预计算）+ bge 重算 top10 + 从 train/test/eval 反推 gold 判据关联 → 全长 pointwise 样本 |
| `sft_picker_v2_qlora.py` | QLoRA（4-bit）微调 picker（bf4 版，显存紧张时用）|
| `sft_picker_v3_bf16.py` | bf16 LoRA 微调 picker（正式版，`picker_adapter_v3`）|
| `eval_3way.py` | 三路对比：v1(bf16旧格式) vs v2(bf4 pointwise) vs v3(bf16 pointwise) |
| `eval_judgement.py` | 判据挂对准确率（v3 选中的设备 x 是否 == gold 判据）|
| `eval_zeroshot.py` | bf16 零样本 pointwise（原版 adapter 直接用 pointwise 提示词，隔离格式 vs 量化）|
| `eval_bf4_vs_v1.py` | bf4 vs 原版（早期评估）|
| `test_dynamic_index.py` | 动态索引验证：加入 → 检索命中 → 懒删除 → 排除 |
| `test_pipeline.py` | `parse_pick` + `backfill_rows_multi` 单元测试 |

## Shell（部署）

| 脚本 | 作用 |
|---|---|
| `a100_vllm_23.sh` | 在 GPU 2/3 上以 TP=2 起 vLLM（含 qwen35-lora / picker / picker_v2 / picker_v3 / rl_route）|
| `auto_train_bf16.sh` | 找 ≥20GB 空闲卡自动起 bf16 训练（断点续训）|
| `auto_retrain.sh` | 找 ≥13GB 空闲卡自动起 QLoRA 训练 |
| `restart_web.sh` | 重启 web server（final 引擎 + picker_v3）|
| `clean_restart_vllm.sh` | 干净重启 vLLM（彻底 detach）|
| `cleanup_vllm.sh` | 彻底清理 vLLM 所有进程（含 Worker/EngineCore 残留）|

## 注意

- 训练数据依赖租服务器上的 `train_routes_top4.json`（4 路 route query 预计算）+ A100 `data/train*.jsonl`。
- 部署时的 `max_model_len` / `max_tokens` 见 `docs/DEPLOYMENT_NOTES.md`。
