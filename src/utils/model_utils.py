import torch
import deepspeed

import sys
sys.path.append("../")

from utils.processor import CodeProcessor
from transformers.tokenization_utils import AddedToken
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.integrations import is_deepspeed_zero3_enabled

from peft import get_peft_model, LoraConfig

def update_new_token(_input_emb, _output_emb, _tokenizer, _src_tokenizer):
    for _id in range(len(_src_tokenizer), len(_tokenizer)):
        _str = _tokenizer.convert_ids_to_tokens(_id)
        _ids = _src_tokenizer.encode(_str, add_special_tokens=False)

        _input_emb.weight.data[_id] = torch.mean(_input_emb.weight.data[_ids], dim=0)
        _output_emb.weight.data[_id] = torch.mean(_output_emb.weight.data[_ids], dim=0)
    
    return _input_emb, _output_emb

def get_model(args):
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_cfg,
        torch_dtype=torch.bfloat16, 
        attn_implementation="flash_attention_2"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_cfg, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    processor = CodeProcessor(args.max_len, tokenizer)
    special_tokens = [AddedToken(t) for t in processor.get_special_token()]
    
    tokenizer.add_special_tokens(
        dict(additional_special_tokens=special_tokens), 
        replace_additional_special_tokens=False
    )

    model.resize_token_embeddings(len(tokenizer))
    
    src_tokenizer = AutoTokenizer.from_pretrained(args.model_cfg, trust_remote_code=True)

    input_emb = model.get_input_embeddings()
    output_emb = model.get_output_embeddings()

    if is_deepspeed_zero3_enabled():
        with deepspeed.zero.GatheredParameters([input_emb.weight, output_emb.weight], modifier_rank=0):
            if torch.distributed.get_rank() == 0:
                input_emb, output_emb = update_new_token(input_emb, output_emb, tokenizer, src_tokenizer)  
    else:
        input_emb, output_emb = update_new_token(input_emb, output_emb, tokenizer, src_tokenizer)

    model.set_input_embeddings(input_emb)
    model.set_output_embeddings(output_emb)

    return model, tokenizer, processor


def get_lora_modules(model):

    print(f"打印模型结构")
    # model_vocab_size = model.get_input_embeddings().weight.size(0)
    # tokenzier_vocab_size = len(tokenizer)
    # print(model.get_input_embeddings().weight.size())
    # print(f"Vocab of the base model: {model_vocab_size}")
    # print(f"Vocab of the tokenizer: {tokenzier_vocab_size}")

    for name, param in model.named_parameters():
        print(name, param.numel(), param.requires_grad)

    # import bitsandbytes
    linear_classes = [torch.nn.Linear] # , bitsandbytes.nn.Linear4bit
    target_modules = set()

    for name, module in model.named_modules():
        if any([isinstance(module, cls) for cls in linear_classes]):
            parts = name.split('.')
            target_modules.add(parts[-1])

    print(f"Target modules for LoRA: {target_modules}")
    # return list(target_modules)

def get_lora_model(model):

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )
    # {'down_proj', 'o_proj', 'q_proj', 'k_proj', 'v_proj', 'up_proj', 'lm_head', 'gate_proj'}
    model = get_peft_model(model, lora_config)

    return model

if __name__ == "__main__":
    model_path = "/data/llmweights/codellama/CodeLlama-7b-hf"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
    )
    get_lora_modules(model)