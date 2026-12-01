#!/bin/bash
source ~/env312/bin/activate
cd ~
# 杀掉可能还在 OOM 空转的旧训练（断点续训，重启会从 checkpoint 继续）
pkill -f 'sft_picker_v3_bf16.py' 2>/dev/null
sleep 2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 找空闲 ≥20GB 的卡（expandable_segments 能省 ~1GB 缓存预留，20GB 够塞）
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F',' '$2+0 >= 20000 {print $1; exit}')
if [ -z "$GPU" ]; then
  echo "no GPU with >=20GB free"
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits
  exit 1
fi
export CUDA_VISIBLE_DEVICES=$GPU
setsid python ~/sft_picker_v3_bf16.py > ~/sft_v3.log 2>&1 < /dev/null &
disown
echo "started bf16 SFT on GPU $GPU"
