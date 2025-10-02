RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=29501
WORLD_SIZE=1
export CUDA_VISIBLE_DEVICES=0,1 #0,1
DEVICE_NUM=2

# 原始的deepspeed config有对AdamW的优化 但由于gcc版本的问题无法使用 可考虑在reflectioncoder_clone中升级配置
export LD_LIBRARY_PATH=/home/dizaiyuan/miniconda3/envs/reflectioncoder/lib/:$LD_LIBRARY_PATH
#export LD_LIBRARY_PATH=/home/dizaiyuan/miniconda3/envs/reflectioncoder_clone/lib/:$LD_LIBRARY_PATH

current_time=$(date +%Y%m%d_%H%M%S)
model_cfg=/data/llmweights/codellama/CodeLlama-7b-hf #meta-llama/CodeLlama-7b-Python-hf
out_dir=runs/relfection_coder_code_llama_7b_$current_time
echo $out_dir

torchrun \
  --node_rank ${RANK} \
  --master_addr ${MASTER_ADDR} \
  --master_port ${MASTER_PORT} \
  --nnodes ${WORLD_SIZE} \
  --nproc_per_node ${DEVICE_NUM} train.py \
  --deepspeed config/stage_1.json \
  --learning_rate 5e-5 \
  --lr_scheduler_type cosine \
  --per_device_train_batch_size 1 \
  --max_len 4096 \
  --save_steps 100 \
  --warmup_ratio 0.05 \
  --logging_steps 10 \
  --seed 3407 \
  --num_train_epochs 2 \
  --report_to tensorboard \
  --remove_unused_columns false \
  --bf16 \
  --do_train \
  --save_safetensors \
  --save_only_model \
  --gradient_checkpointing \
  --train_file data/train/code_instruct.jsonl data/train/reflection_gpt.jsonl data/train/reflection_ds.jsonl data/train/reflection_gpt.jsonl data/train/reflection_ds.jsonl \
  --logit \
  --block_mask \
  --block_order tce \
  --model_cfg ${model_cfg} \
  --output_dir ${out_dir} \
  --gradient_accumulation_steps 256 # 总计512