"""LoRA 微调训练脚本。

本脚本使用 Hugging Face Trainer + PEFT 实现 LoRA 微调。
支持 Alpaca 格式的数据集（json 数组，包含 instruction, input, output）。

用法示例：
    python scripts/train_lora.py --model_name_or_path "Qwen/Qwen2.5-3B-Instruct" --data_path "数据集/train_alpaca.json" --output_dir "outputs/lora_v1"
"""
import os
import sys
import json
import argparse
import torch
import gc
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    set_seed
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training
)

# 强制屏蔽 bitsandbytes，防止报错
sys.modules["bitsandbytes"] = None

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True, help="基座模型路径或名称")
    parser.add_argument("--data_path", type=str, required=True, help="训练数据路径 (Alpaca json)")
    parser.add_argument("--output_dir", type=str, default="outputs/lora_result", help="输出目录")
    parser.add_argument("--max_length", type=int, default=512, help="最大序列长度 (建议显存不足时设为 512)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16, help="梯度累积步数")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="学习率")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--save_steps", type=int, default=100, help="保存步数")
    parser.add_argument("--logging_steps", type=int, default=10, help="日志步数")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="断点恢复路径")
    return parser.parse_args()

# 自定义 Trainer，每一步都清理显存和内存
class CleanTrainer(Trainer):
    def training_step(self, model, inputs, num_items_in_batch=None):
        # 执行标准的训练步
        res = super().training_step(model, inputs, num_items_in_batch)
        
        # 激进清理：清理显存缓存和 Python 垃圾回收
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        return res

def main():
    args = parse_args()
    set_seed(args.seed)

    print(f"Loading model from {args.model_name_or_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    tokenizer.padding_side = "right"
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    print(f"Loading data from {args.data_path}...")
    dataset = load_dataset("json", data_files=args.data_path, split="train")

    def preprocess_function(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        output_text = example.get("output", "")

        # 仅在助手回答部分计算损失，提示部分标注为 -100
        prompt_messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": input_text}
        ]

        try:
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception:
            prompt_text = f"{instruction}\n\n{input_text}\n\n"

        prompt_ids = tokenizer(
            prompt_text,
            add_special_tokens=False
        )["input_ids"]

        answer_ids = tokenizer(
            output_text + tokenizer.eos_token,
            add_special_tokens=False
        )["input_ids"]

        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids.copy()

        # 长度截断，保持 labels 对齐
        if len(input_ids) > args.max_length:
            input_ids = input_ids[-args.max_length:]
            labels = labels[-args.max_length:]

        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

    tokenized_dataset = dataset.map(preprocess_function, remove_columns=dataset.column_names)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        fp16=True,
        remove_unused_columns=False,
        dataloader_num_workers=0, # 必须为 0，防止死锁
        report_to="none"
    )

    # 使用自定义的 CleanTrainer
    trainer = CleanTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True)
    )

    print("Starting training...")
    resume_ckpt = args.resume_from_checkpoint if hasattr(args, 'resume_from_checkpoint') else None
    trainer.train(resume_from_checkpoint=resume_ckpt)
    
    print(f"Saving model to {args.output_dir}...")
    trainer.save_model(args.output_dir)

if __name__ == "__main__":
    main()