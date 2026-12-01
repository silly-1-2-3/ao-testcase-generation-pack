#!/bin/bash
# 彻底清理所有相关进程
pkill -9 -f 'vllm serve /home/yehaotian/models/Qwen/Qwen3.5-9B' 2>/dev/null
pkill -9 -f 'a100_vllm_23.sh' 2>/dev/null
sleep 5
# 确认干净
echo "=== 清理后剩余 vllm 进程 ==="
pgrep -af 'vllm serve /home/yehaotian' | grep -v bash || echo "(无)"
# 启动（setsid 完全脱离）
setsid bash /home/yehaotian/a100_vllm_23.sh >/dev/null 2>&1 </dev/null &
disown
echo "started, waiting 90s..."
sleep 90
echo "=== 90s 后进程 ==="
pgrep -af 'vllm serve /home/yehaotian' | grep -v bash | head -1 || echo "(无进程)"
echo "=== 日志尾部 ==="
tail -5 /home/yehaotian/vllm_4lora.log 2>/dev/null
echo "=== 健康 ==="
curl -s --max-time 8 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -oE '"id":"(picker_v2|rl_route|picker)"' | head -3 || echo "(未就绪)"
