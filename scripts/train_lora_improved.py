"""改进的LoRA微调训练脚本（针对信息抽取任务）。

针对四元组抽取任务进行优化：
- 改进的数据预处理，确保格式一致性
- 添加验证集监控过拟合
- 调整学习率和训练参数
- 加入长序列处理
- 支持断点恢复和模型保存

用法示例：
    python scripts/train_lora_improved.py \
        --model_name_or_path "Qwen/Qwen2.5-3B-Instruct" \
        --data_path "数据集/train_alpaca_ie_improved.json" \
        --output_dir "outputs/lora_ie_v2" \
        --lora_r 16 \
        --num_train_epochs 5 \
        --batch_size 2 \
        --learning_rate 1e-4
"""
import os
import sys
import json
import argparse
import torch
import gc
from pathlib import Path
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    set_seed,
    EarlyStoppingCallback
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)

# 强制屏蔽 bitsandbytes，防止报错
sys.modules["bitsandbytes"] = None


def parse_args():
    parser = argparse.ArgumentParser(description='改进的LoRA微调脚本')
    
    # 模型和数据路径
    parser.add_argument("--model_name_or_path", type=str, required=True, 
                        help="基座模型路径或名称")
    parser.add_argument("--data_path", type=str, required=True, 
                        help="训练数据路径 (改进的Alpaca JSON格式)")
    parser.add_argument("--output_dir", type=str, default="outputs/lora_ie_improved", 
                        help="输出目录")
    
    # 模型参数
    parser.add_argument("--max_length", type=int, default=1024, 
                        help="最大序列长度 (针对IE任务增加到1024)")
    parser.add_argument("--lora_r", type=int, default=16, 
                        help="LoRA rank (默认16，提高容量)")
    parser.add_argument("--lora_alpha", type=int, default=32, 
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, 
                        help="LoRA dropout")
    parser.add_argument("--target_modules", type=str, default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                        help="LoRA target modules (逗号分隔)")
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, default=2, 
                        help="Batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, 
                        help="梯度累积步数 (有效BS = batch_size * accumulation_steps)")
    parser.add_argument("--learning_rate", type=float, default=1e-4, 
                        help="学习率 (降低以提高稳定性)")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, 
                        help="预热比例 (添加warmup提高稳定性)")
    parser.add_argument("--num_train_epochs", type=int, default=5, 
                        help="训练轮数")
    parser.add_argument("--save_steps", type=int, default=100, 
                        help="保存检查点步数")
    parser.add_argument("--logging_steps", type=int, default=10, 
                        help="日志打印步数")
    parser.add_argument("--eval_steps", type=int, default=100,
                        help="验证评估步数")
    
    # 其他参数
    parser.add_argument("--seed", type=int, default=42, 
                        help="随机种子")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, 
                        help="断点恢复路径")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="验证集比例")
    parser.add_argument("--early_stopping_patience", type=int, default=3,
                        help="早停耐心值 (多少个eval轮次无改进后停止)")
    parser.add_argument("--device_map", type=str, default="auto",
                        help="设备映射 (auto/cuda/cpu)")
    
    return parser.parse_args()


class ImprovedTrainer(Trainer):
    """改进的Trainer，支持内存管理和日志"""
    
    def training_step(self, model, inputs, num_items_in_batch=None):
        # 执行标准的训练步
        res = super().training_step(model, inputs, num_items_in_batch)
        
        # 激进清理：清理显存缓存和 Python 垃圾回收
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        return res


def create_data_splits(dataset, val_ratio=0.1, seed=42):
    """创建训练集和验证集"""
    split_dataset = dataset.train_test_split(test_size=val_ratio, seed=seed)
    return split_dataset['train'], split_dataset['test']


def normalize_pretrained_path(path_or_repo_id: str) -> str:
    """Normalize local Windows paths before passing them to from_pretrained."""
    value = str(path_or_repo_id).strip().strip('"').strip("'")
    if os.path.exists(value):
        return value

    # Common typo/copy issue: C\Users\... instead of C:\Users\...
    if len(value) >= 3 and value[0].isalpha() and value[1] in {"\\", "/"}:
        candidate = value[0] + ":" + value[1:]
        if os.path.exists(candidate):
            print(f"检测到 Windows 路径缺少冒号，已自动修正为: {candidate}")
            return candidate
        raise ValueError(
            "模型路径看起来像 Windows 本地路径，但缺少盘符冒号。"
            f"当前值: {value}\n"
            f"请改成类似: {value[0]}:{value[1:]}"
        )

    # A path-like value with backslashes is not a valid HuggingFace repo id.
    if "\\" in value and not os.path.exists(value):
        raise ValueError(
            "模型路径不存在或格式不正确。Windows 本地路径应包含盘符冒号，例如 "
            r"C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen3-4B。"
            f"\n当前值: {value}"
        )

    return value


def main():
    args = parse_args()
    args.model_name_or_path = normalize_pretrained_path(args.model_name_or_path)
    set_seed(args.seed)
    
    print("="*70)
    print("改进的LoRA微调脚本 - 针对四元组信息抽取任务")
    print("="*70)

    # ===== 1. 加载模型和分词器 =====
    print(f"\n[1/5] 加载模型: {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    tokenizer.padding_side = "right"
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map=args.device_map
    )

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # ===== 2. 配置LoRA =====
    print(f"\n[2/5] 配置LoRA参数:")
    print(f"  - Rank: {args.lora_r}")
    print(f"  - Alpha: {args.lora_alpha}")
    print(f"  - Dropout: {args.lora_dropout}")
    
    target_modules = args.target_modules.split(',')
    
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        modules_to_save=None,
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # ===== 3. 加载和预处理数据 =====
    print(f"\n[3/5] 加载训练数据: {args.data_path}")
    dataset = load_dataset("json", data_files=args.data_path, split="train")
    print(f"  总样本数: {len(dataset)}")
    
    # 创建训练集和验证集
    train_dataset, val_dataset = create_data_splits(dataset, args.val_ratio, args.seed)
    print(f"  训练集: {len(train_dataset)}")
    print(f"  验证集: {len(val_dataset)}")

    def preprocess_function(example):
        """针对IE任务的数据预处理"""
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        output_text = example.get("output", "")

        # 构建聊天格式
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
        except Exception as e:
            # 降级处理
            prompt_text = f"{instruction}\n\n{input_text}\n\n"

        # 分别对prompt和answer进行tokenize
        prompt_ids = tokenizer(
            prompt_text,
            add_special_tokens=False,
            padding=False,
            truncation=False
        )["input_ids"]

        answer_ids = tokenizer(
            output_text + tokenizer.eos_token,
            add_special_tokens=False,
            padding=False,
            truncation=False
        )["input_ids"]

        input_ids = prompt_ids + answer_ids
        # 只在answer部分计算损失
        labels = [-100] * len(prompt_ids) + answer_ids.copy()

        # 长度截断
        if len(input_ids) > args.max_length:
            # 保留末尾部分（通常包含完整的answer）
            input_ids = input_ids[-args.max_length:]
            labels = labels[-args.max_length:]

        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

    print("  预处理训练集...")
    tokenized_train_dataset = train_dataset.map(
        preprocess_function,
        remove_columns=train_dataset.column_names,
        batch_size=100,
        batched=False,
        desc="Processing train dataset"
    )
    
    print("  预处理验证集...")
    tokenized_val_dataset = val_dataset.map(
        preprocess_function,
        remove_columns=val_dataset.column_names,
        batch_size=100,
        batched=False,
        desc="Processing val dataset"
    )

    # ===== 4. 设置训练参数 =====
    print(f"\n[4/5] 设置训练参数:")
    print(f"  - 学习率: {args.learning_rate}")
    print(f"  - 批大小: {args.batch_size}")
    print(f"  - 梯度累积步数: {args.gradient_accumulation_steps}")
    print(f"  - 有效批大小: {args.batch_size * args.gradient_accumulation_steps}")
    print(f"  - 最大序列长度: {args.max_length}")
    print(f"  - 训练轮数: {args.num_train_epochs}")
    
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        save_total_limit=3,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to="none",
        seed=args.seed,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
    )

    # ===== 5. 创建Trainer并训练 =====
    print(f"\n[5/5] 初始化训练器...")
    
    trainer = ImprovedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=0.001
            )
        ]
    )

    print("="*70)
    print("开始训练...")
    print("="*70 + "\n")
    
    # 恢复从检查点
    resume_ckpt = None
    if args.resume_from_checkpoint:
        resume_ckpt = args.resume_from_checkpoint
        print(f"从检查点恢复: {resume_ckpt}\n")
    
    # 开始训练
    trainer.train(resume_from_checkpoint=resume_ckpt)
    
    # 保存最终模型
    print("\n" + "="*70)
    print(f"保存模型到: {args.output_dir}")
    print("="*70)
    trainer.save_model(args.output_dir)
    
    # 保存训练配置
    config_path = Path(args.output_dir) / 'training_config.json'
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    
    print(f"✓ 训练完成！模型已保存到: {args.output_dir}")
    print(f"✓ 训练配置已保存到: {config_path}")


if __name__ == "__main__":
    main()
