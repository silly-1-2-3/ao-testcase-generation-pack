# 部署注意事项：max_tokens / max_model_len 控制点

> 为了在显存紧张的 A100（GPU 2/3 被其他用户占用）上跑通 task-6 实验，我把多处
> `max_tokens` / `max_model_len` 调小了。**最终部署（显存充足时）务必把这些值调大**：
> 宁可慢、不能超长度被截断。

## 控制点清单

| 位置 | 变量 | 实验值（当前） | 部署建议 | 说明 |
|---|---|---|---|---|
| vLLM 启动脚本 `a100_vllm_23.sh` | `--max-model-len` | 2048 | **≥ 4096** | 总长度上限（prompt + 生成）。2048 是给 GPU 2/3 省 KV cache |
| vLLM 启动脚本 `a100_vllm_23.sh` | `--gpu-memory-utilization` | 0.35 | **0.85**（原值） | KV cache 占比，显存足就调回 |
| web server 启动参数 | `--max-tokens`（→ `INFER_MAX_TOKENS`） | 2048 | **< max-model-len，按需 ≥ 2048** | 生成模型（qwen35-lora）单次输出上限 |
| `retrieval/production/final_pipeline.py` `_chat()` | `max_tokens` 默认值 | 1024 | 按需（route query 短，1024 够） | route query 生成的输出上限 |
| `retrieval/production/final_pipeline.py` `pick()` | `max_tokens` | 256 | 按需（picker 输出 ~30 token，256 够） | picker pointwise 输出上限 |
| 训练脚本 `sft_picker_v3_bf16.py` / `sft_picker_v2_qlora.py` | `MAX_LEN` | 2048 | 训练期，与部署无关 | 训练序列长度截断 |

## 关键约束

- `max_tokens`（生成输出）必须 **< `--max-model-len`**（vLLM 总长度上限），否则 vLLM 报
  `400 max_tokens cannot be greater than max_model_len`。
- 生成表格实测约 1300 token，加上 prompt（compressed 模式约 600 token）≈ 1900 token，
  所以 `--max-model-len` 至少 2048 才能跑通；**正式部署建议 4096**，留足余量。

## 部署时怎么改

1. `a100_vllm_23.sh`（或线上 vLLM 启动脚本）：
   - `--max-model-len 4096`（或更大）
   - `--gpu-memory-utilization 0.85`
2. web server 启动命令：`--max-tokens 2048` 保持或按需调大（但必须 < max-model-len）。
3. `final_pipeline.py` 的 `pick()` 与 `_chat()` 的 `max_tokens` 一般不用动
   （picker/route query 输出都很短），除非要更长的 route query。

## Python 依赖（Excel 导出）

- **`xlwt`**（写 .xls / BIFF 格式）：表格下载、对比版下载、合并导出、发送到合作者
  现在都输出 `.xls`（不再 `.xlsx`），由 `web/xlsx_export.py` 的
  `build_simple_workbook_xls` / `build_ao_workbook_xls` 生成。
  安装：`pip install xlwt`（当前 A100 已装 1.3.0）。
- 代码里是**函数内懒加载**（`import xlwt` 写在函数体里），所以就算环境没装 xlwt，
  web server 也能正常启动；只有触发 .xls 导出时才会报错。部署前记得装。
- 其它 Excel 依赖：`openpyxl` 仅用于本仓库外的读回/调试，运行期不依赖。
