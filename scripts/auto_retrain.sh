#!/bin/bash
source ~/env312/bin/activate
cd ~
# 杀掉可能还在 OOM 空转的旧训练（脚本带断点续训，重启会从 checkpoint 继续）
pkill -f 'sft_picker_v2_qlora.py' 2>/dev/null
sleep 2
# 找空闲 ≥13GB 的卡
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F',' '$2+0 >= 13000 {print $1; exit}')
if [ -z "$GPU" ]; then
  echo "no GPU with >=13GB free"
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits
  exit 1
fi
export CUDA_VISIBLE_DEVICES=$GPU
echo "using GPU $GPU (free >=13GB)"
nohup python ~/sft_picker_v2_qlora.py > ~/sft_v2.log 2>&1 &
echo "started pid=$! on GPU $GPU"
