# 启动命令

```bash
# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: path to the GLM-5.3-Flash-w8a8 checkpoint directory
# ============================================================

MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash

export HCCL_BUFFSIZE=1536
unset ASCEND_LAUNCH_BLOCKING

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --quantization modelslim \
    --attention-backend ascend \
    --device npu \
    --tp-size 16 --nnodes 1 \
    --chunked-prefill-size 4096 \
    --max-prefill-tokens 8192 \
    --trust-remote-code \
    --mem-fraction-static 0.78 \
    --page-size 128 \
    --served-model-name GLM-5.3-Flash \
    --cuda-graph-bs-decode 16 \
    --max-running-requests 16 \
    --load-balance-method round_robin \
    --enable-multimodal \
    --moe-a2a-backend deepep --deepep-mode auto \
    --speculative-draft-model-path "$MODEL_PATH" \
    --speculative-algorithm NEXTN \
    --speculative-num-steps 3 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 4 \
    --watchdog-timeout 9000 \
    --host 127.0.0.1 --port 8810
```

# 请求测试

```bash
curl http://127.0.0.1:8810/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-Flash",
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'

curl http://127.0.0.1:8810/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-Flash",
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "https://raw.githubusercontent.com/sgl-project/sglang/main/examples/assets/example_image.png"}},
          {"type": "text", "text": "Describe this image."}
        ]
      }
    ]
  }'
```

# 精度测试

```bash
sgl-eval run gsm8k \
  --base-url http://127.0.0.1:8810/v1 \
  --num-examples 10 --max-tokens 16384
```

# 性能测试

```bash
# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: local path to the model weights (tokenizer source for the benchmark);
#               on 950PR/DT Series use GLM-5.3-Flash-w8a8-mxfp8
# ============================================================

MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8

python -m sglang.benchmark.serving \
    --dataset-name image \
    --backend sglang-oai-chat \
    --model "${MODEL_PATH}" \
    --host 127.0.0.1 \
    --port 8810 \
    --image-count 2 \
    --image-resolution 720p \
    --random-input-len 128 \
    --random-output-len 1024 \
    --max-concurrency 8 \
    --num-prompts 8
```
