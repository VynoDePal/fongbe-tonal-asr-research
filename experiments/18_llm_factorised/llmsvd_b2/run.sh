set -u
cd /workspace/zindi
for i in $(seq 60); do [ -e model/omniASR-LLM-300M-v2.pt ] && break; grep -q -E 'FAILED|ERROR' logs/llmsvd_download.log && break; sleep 10; done
cat logs/llmsvd_download.log; ls -la model | grep -i llm
[ -e model/omniASR-LLM-300M-v2.pt ] || { echo TELECHARGEMENT_NON_TERMINE; exit 1; }
taskset -c 0-3 /workspace/omni-venv/bin/python -I /tmp/llmsvd_inspect.py
df -h /workspace | tail -1
