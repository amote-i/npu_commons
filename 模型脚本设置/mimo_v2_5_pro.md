# 启动命令

```bash
# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/path/to/MiMo-V2.5-Pro-FP4-DFlash

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --host 127.0.0.1 --port 6688 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --swa-full-tokens-ratio 0.3 \
    --moe-a2a-backend deepep \
    --deepep-mode auto
```

# 请求测试

```bash
curl http://127.0.0.1:6688/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiMo-V2.5-Pro-FP4-DFlash",
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'
```

# 精度测试

```bash
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:6688/v1 \
  --num-examples 10 --max-tokens 16384
```

# 性能测试

```bash
python -m sglang.benchmark.serving \
    --dataset-name random \
    --backend sglang \
    --host 127.0.0.1 \
    --port 6688 \
    --max-concurrency 64 \
    --num-prompts 64 \
    --random-input-len 1000 \
    --random-output-len 100 \
    --random-range-ratio 1 \
    --seed 1
```

# 新脚本

```bash
MODEL_PATH=/path/to/MiMo-V2.5-Pro-FP4-DFlash

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1
export HCCL_BUFFSIZE=300
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=32
export SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1
export SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_SET_CPU_AFFINITY=1
export STREAMS_PER_DEVICE=32

# Prefill and decode share one process and one DeepEP EP group: normal
# dispatch serves prefill batches, low-latency dispatch serves decode
# batches. DEEPEP_HYBRID_DEPLOYMENT selects the isolated window layout for
# this mixed use, and the single HCCL buffer must cover both paths, so it
# uses the larger prefill-side value.
export DEEPEP_HYBRID_DEPLOYMENT=1
export DEEPEP_HCCL_BUFFSIZE=2500
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=0
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=4096
export DEEPEP_NORMAL_LONG_SEQ_ROUND=10

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --host 127.0.0.1 --port 6688 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --tp-size 8 \
    --chunked-prefill-size 16384 \
    --max-running-requests 32 \
    --mem-fraction-static 0.85 \
    --max-total-tokens 800000 \
    --swa-full-tokens-ratio 0.3 \
    --cuda-graph-bs-decode 1 2 4 8 12 16 20 24 28 32 \
    --moe-a2a-backend deepep \
    --deepep-mode auto
```