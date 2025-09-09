export HCCL_IF_IP=141.61.39.129
export GLOO_SOCKET_IFNAME="enp48s3u1u1"
export TP_SOCKET_IFNAME="enp48s3u1u1"
export HCCL_SOCKET_IFNAME="enp48s3u1u1"
export DISAGGREGATED_PREFILL_RANK_TABLE_PATH=/home/r00934900/ranktable.json

export PYTHONPATH=/mnt/nfs/r00934900/dp_vllm/vllm-ascend:/mnt/nfs/r00934900/dp_vllm/vllm:${PYTHONPATH} 
export VLLM_LLMDD_ABORT_REQUEST_TIMEOUT=600

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2 $LD_PRELOAD

# export VLLM_LOGGING_LEVEL="debug"
export VLLM_DP_SIZE=$1
export VLLM_DP_MASTER_IP=$2
export VLLM_DP_MASTER_PORT=$3
export VLLM_DP_RANK_LOCAL=$4
export VLLM_DP_RANK=$5
export VLLM_DP_SIZE_LOCAL=$7
#export HCCL_DETERMINISTIC=True
export HCCL_BUFFSIZE=1024
export TASK_QUEUE_ENABLE=1

export  VLLM_TORCH_PROFILER_DIR="/home/r00934900/vllm_profile"
export VLLM_USE_V1=1
export VLLM_ASCEND_ENABLE_FLASHCOMM=1
export VLLM_ASCEND_EXTERNAL_DP_LB_ENABLED=1

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

#export VLLM_WORKER_MULTIPROC_METHOD="fork"
#export VLLM_ASCEND_EXTERNAL_DP_LB_ENABLED=1
rm -rf ./.torchair_cache

vllm serve /mnt/nfs/levis/DeepSeek-R1_w8a8_vllm \
    --host 0.0.0.0 \
    --port $6 \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --seed 1024 \
    --disable-log-requests \
    --disable-log-stats \
    --served-model-name dsv3 \
    --max-model-len 12000 \
    --max-num-batched-tokens 16382 \
    --trust-remote-code \
    --max-num-seqs 28 \
    --gpu-memory-utilization 0.96 \
    --quantization ascend \
    --no-enable-prefix-caching \
    --kv-transfer-config \
    '{"kv_connector": "LLMDataDistCMgrConnector",
      "kv_buffer_device": "npu",
      "kv_role": "kv_consumer",
      "kv_parallel_size": "1",
      "kv_port": "20001",
      "engine_id": "0",
      "kv_connector_module_path": "vllm_ascend.distributed.llmdatadist_c_mgr_connector"
    }' \
    --additional-config \
    '{"ascend_scheduler_config":{"enabled":true}, "torchair_graph_config":{"enabled":true,"enable_kv_nz":false,"enable_multistream_mla":true,"enable_multistream_moe":true,"graph_batch_sizes":[28], "enable_super_kernel":false, "use_cached_graph":true},"enable_weight_nz_layout":false, "expert_tensor_parallel_size":1,"dynamic_eplb":true, "num_iterations_eplb_update":400,"gate_eplb":false, "num_wait_worker_iterations":64,"expert_map_path":"/mnt/nfs/r00934900/expert_map32.json"}' > "output.log"
