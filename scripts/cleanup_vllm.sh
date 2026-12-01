#!/bin/bash
# 彻底清理 vLLM 所有进程（主进程 + Worker + EngineCore）
pkill -9 -f 'vllm serve /home/yehaotian' 2>/dev/null
pkill -9 -f 'VLLM::Worker' 2>/dev/null
pkill -9 -f 'VLLM::EngineCore' 2>/dev/null
pkill -9 -f 'a100_vllm_23.sh' 2>/dev/null
sleep 8
echo "=== GPU 空闲（清理后）==="
nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits
echo "=== GPU 2/3 残留进程 ==="
for g in 2 3; do
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -i $g 2>/dev/null
done
