#
lora_dir=runs/reflection_coder_code_llama_7b_20250922_194215/checkpoint-200
base_dir=/data/llmweights/SenseLLM/ReflectionCoder-DS-6.7B
output_dir=runs/reflection_coder_DS-6.7B
template=reflection

export LD_LIBRARY_PATH=/home/dizaiyuan/miniconda3/envs/reflectioncoder/lib/:$LD_LIBRARY_PATH
# NOTE 提前将数据下载至 ～/.cache/evalplus
export CUDA_VISIBLE_DEVICES=0,1
DEVICE_NUM=2

# use lora
#python test.py -tp ${DEVICE_NUM} -p ${base_dir} -a ${lora_dir} -o ${output_dir} -t humaneval mbpp #multiple 需要其他backend
# no lora
python test.py -tp ${DEVICE_NUM} -p ${base_dir} -o ${output_dir} -t humaneval mbpp -tem ${template} #multiple 需要其他backend
