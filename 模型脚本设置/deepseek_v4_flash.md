# 启动命令

```bash
# ============================================================
# Before running, update the following variable:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/path/to/DeepSeek-V4-Flash-w8a8-mtp

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export INF_NAN_MODE_FORCE_DISABLE=1
export SGLANG_DSV4_FP4_EXPERTS=False
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_FP8_WO_A_GEMM=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_NPU_USE_MULTI_STREAM=1

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --host 127.0.0.1 --port 6688 \
    --trust-remote-code \
    --attention-backend dsv4 \
    --device npu \
    --page-size 128 \
    --tp-size 8 \
    --quantization modelslim \
    --kv-cache-dtype bfloat16
```

# 请求测试

```bash
curl http://127.0.0.1:6688/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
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