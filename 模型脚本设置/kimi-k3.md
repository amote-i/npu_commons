# ============================================================
# Before running, update the following variables:
#   MODEL_PATH: path to the model weights directory
#   TOKENIZER_PATH: path to the Kimi-K3 tokenizer directory (defaults to MODEL_PATH)
#   NODE_IPS: IP addresses of each node in the cluster
#   HCCL_SOCKET_IFNAME: network interface name for HCCL (may differ per node)
#   GLOO_SOCKET_IFNAME: network interface name for Gloo (may differ per node)
# ============================================================

MODEL_PATH=/path/to/Kimi-K3-W4A8
TOKENIZER_PATH=$MODEL_PATH
NODE_IPS=('<your node1 ip>' '<your node2 ip>')

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# Uncomment and set these when the node has multiple network interfaces.
# export HCCL_SOCKET_IFNAME=<network-interface>
# export GLOO_SOCKET_IFNAME=<network-interface>
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_PP_LAYER_PARTITION=47,46

LOCAL_HOST1=`hostname -I|awk -F " " '{print$1}'`
LOCAL_HOST2=`hostname -I|awk -F " " '{print$2}'`

for i in "${!NODE_IPS[@]}";
do
    if [[ "$LOCAL_HOST1" == "${NODE_IPS[$i]}" || "$LOCAL_HOST2" == "${NODE_IPS[$i]}" ]];
    then
        python3 -m sglang.launch_server \
        --model-path $MODEL_PATH \
        --tokenizer-path $TOKENIZER_PATH \
        --host ${NODE_IPS[$i]} --port 6688 \
        --nnodes 2 \
        --dist-init-addr ${NODE_IPS[0]}:5000 \
        --node-rank $i \
        --trust-remote-code \
        --attention-backend ascend \
        --device npu \
        --quantization modelslim \
        --dtype bfloat16 \
        --tp-size 16 \
        --pp-size 2 \
        --mem-fraction-static 0.85 \
        --chunked-prefill-size 4096 \
        --context-length 32768 \
        --max-running-requests 16 \
        --max-mamba-cache-size 64 \
        --disable-overlap-schedule \
        --cuda-graph-backend-decode disabled
        break
    fi
done