#!/bin/bash
exec > /home/yehaotian/vllm_4lora.log 2>&1
set -x
source "$HOME/env312/bin/activate"
export VLLM_USE_V1=1
export CUDA_VISIBLE_DEVICES=2,3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
vllm serve /home/yehaotian/models/Qwen/Qwen3.5-9B \
  --served-model-name qwen35-base \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 2 \
  --enable-lora \
  --max-lora-rank 32 \
  --lora-modules qwen35-lora=/home/yehaotian/models/qwen35_lora picker=/home/yehaotian/models/picker_adapter_v1 picker_v2=/home/yehaotian/models/picker_adapter_v2 picker_v3=/home/yehaotian/models/picker_adapter_v3 rl_route=/home/yehaotian/models/rl_route/checkpoint-0256 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.3 \
  --enforce-eager \
  --trust-remote-code \
  --dtype bfloat16
echo "=== vllm exited rc=$? ==="
