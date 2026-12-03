# 启动命令

```bash
# ============================================================
# Before running, update the following variable:
#   MODEL_PATH: path to the model weights directory
# ============================================================

MODEL_PATH=/path/to/Qwen3.6-35B-A3B

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export ASCEND_USE_FIA=1

python3 -m sglang.launch_server \
    --model-path $MODEL_PATH \
    --host 127.0.0.1 --port 6688 \
    --trust-remote-code \
    --attention-backend ascend \
    --device npu \
    --tp-size 2 \
    --dtype bfloat16 \
    --mamba-ssm-dtype bfloat16 \
    --enable-multimodal \
    --mm-attention-backend ascend_attn \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder
```

# 请求测试

```bash
curl http://127.0.0.1:6688/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
  }'

curl http://127.0.0.1:6688/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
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
  --base-url http://127.0.0.1:6688/v1 \
  --num-examples 10 --max-tokens 16384
```

# 性能测试

```bash
# ============================================================
# Before running, update the following variable:
#   MODEL_PATH: local path to the model weights (tokenizer source for the benchmark)
# ============================================================

MODEL_PATH=/path/to/Qwen3.6-35B-A3B

python -m sglang.benchmark.serving \
    --dataset-name image \
    --backend sglang-oai-chat \
    --model "${MODEL_PATH}" \
    --host 127.0.0.1 \
    --port 6688 \
    --image-count 2 \
    --image-resolution 720p \
    --random-input-len 128 \
    --random-output-len 1024 \
    --max-concurrency 8 \
    --num-prompts 8
```
