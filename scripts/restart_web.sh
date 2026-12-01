#!/bin/bash
cd ~/ao_project
source ~/env312/bin/activate
export AO_RETRIEVAL_ENGINE=final
export AO_RETRIEVAL_PROMPTS=/home/yehaotian/ao_project/retrieval/production/data/prompts_nov09.json
pkill -f 'web/server.py' 2>/dev/null
sleep 3
setsid python web/server.py --host 0.0.0.0 --port 8081 --vllm-url http://127.0.0.1:8000/v1 --retrieval-db /home/yehaotian/ao_project/retrieval/production/data/catalog.jsonl --retrieval-bge-model /home/yehaotian/models/BAAI/bge-m3-ft5 --retrieval-data-kind production --retrieval-data-label "2751 设备库（最终流水线：多路检索 + bge-m3-ft5 + LLM picker）" --device-retrieval-mode annotate --max-tokens 2048 > ~/web_server.log 2>&1 < /dev/null &
disown
echo "restarted web server pid=$!"
