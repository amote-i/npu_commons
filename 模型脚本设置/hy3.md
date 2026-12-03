# 启动命令

```bash
# ============================================================
# Before running, update the following variable:
#   MODEL_PATH: path to the model weights directory
# ============================================================

# Performance tuning
export SGLANG_SET_CPU_AFFINITY=1
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0

# CANN environment (adjust paths to match your installation)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# Ascend NPU settings
export ASCEND_USE_FIA=1
export STREAMS_PER_DEVICE=32
export HCCL_BUFFSIZE=3000
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo

# SGLang settings
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1

MODEL_PATH="/path/to/Hy3"

python3 -m sglang.launch_server \
    --model-path ${MODEL_PATH} \
    --attention-backend ascend \
    --reasoning-parser auto \
    --tool-call-parser auto \
    --device npu \
    --tp-size 16 \
    --host 0.0.0.0 \
    --port 9999 \
    --mem-fraction-static 0.84 \
    --dtype bfloat16 \
    --base-gpu-id 0 \
    --prefill-max-requests 40 \
    --max-running-requests 40 \
    --cuda-graph-bs-decode 4 8 16 20 24 28 32 36 40 \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 2 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 3
```

# 请求测试

```bash
curl http://127.0.0.1:9999/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
  
curl http://127.0.0.1:9999/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 64,
    "temperature": 0.9,
    "chat_template_kwargs": {"reasoning_effort": "no_think"}
  }'

curl http://127.0.0.1:9999/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Solve: if 3x + 7 = 22, what is x?"}],
    "max_tokens": 8192,
    "temperature": 0.9,
    "chat_template_kwargs": {"reasoning_effort": "high"}
  }'
```

# 精度测试

```bash
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:9999/v1 \
  --num-examples 10 --max-tokens 16384
```

# 性能测试

```bash
python -m sglang.benchmark.serving \
    --dataset-name random \
    --backend sglang \
    --host 127.0.0.1 \
    --port 9999 \
    --max-concurrency 64 \
    --num-prompts 64 \
    --random-input-len 1000 \
    --random-output-len 100 \
    --random-range-ratio 1 \
    --seed 1
```
