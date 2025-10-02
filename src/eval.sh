# NOTE 该部分在本机执行
# NOTE 提前清空pkl缓存 ～/.cache/evalplus
# NOTE 作者可能使用的是公榜的baseline数据 若本地再运行 性能略有差异 且使用sanitize 主要是humaneval的性能有波动 之后统一不再使用sanitize

out_dir=runs/reflection_coder_DS-6.7B

python ~/evalplus-0.2.1/tools/sanitize.py --dataset humaneval --samples ~/reflectioncoder/src/${out_dir}/results/humaneval.jsonl
python ~/evalplus-0.2.1/tools/sanitize.py --dataset mbpp --samples ~/reflectioncoder/src/${out_dir}/results/mbpp.jsonl

evalplus.evaluate --dataset humaneval --samples ${out_dir}/results/humaneval-sanitized.jsonl
evalplus.evaluate --dataset mbpp --samples ${out_dir}/results/mbpp-sanitized.jsonl