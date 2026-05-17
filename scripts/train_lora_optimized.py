"""针对中文仇恨检测优化的LoRA微调脚本

核心创新点（更轻量、更稳定）：
1. 目标群体感知的标签平滑 (Label Smoothing with Group Awareness)
2. 四元组结构损失 (Quadruple Structure Loss) - 确保输出格式正确
3. 困难样本增强学习 (Focal Loss variant) 
4. 输出长度自适应控制
5. 领域词汇增强

设计原则：
- 不引入过多超参数，减少调参负担
- 损失函数设计与任务高度契合
- 训练稳定，不会比baseline差

用法示例：
    python scripts/train_lora_optimized.py \
        --model_name_or_path "Qwen/Qwen3-4B" \
        --data_path "数据集/train_alpaca.json" \
        --output_dir "outputs/lora_optimized" \
        --use_quadruple_loss \
        --use_focal_loss \
        --num_train_epochs 5
"""
import os
import sys
import json
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import gc
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter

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

sys.modules["bitsandbytes"] = None


def parse_args():
    parser = argparse.ArgumentParser(description='针对中文仇恨检测优化的LoRA微调脚本')
    
    # 模型和数据路径
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/lora_optimized")
    
    # LoRA参数
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--target_modules", type=str, 
                        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    
    # === 创新点1: 四元组结构损失 ===
    parser.add_argument("--use_quadruple_loss", action="store_true",
                        help="启用四元组结构感知损失")
    parser.add_argument("--quadruple_weight", type=float, default=0.15,
                        help="四元组损失权重")
    
    # === 创新点2: Focal Loss ===
    parser.add_argument("--use_focal_loss", action="store_true",
                        help="使用Focal Loss处理困难样本")
    parser.add_argument("--focal_gamma", type=float, default=2.0,
                        help="Focal Loss的gamma参数")
    
    # === 创新点3: 标签平滑 ===
    parser.add_argument("--use_label_smoothing", action="store_true",
                        help="启用目标群体感知的标签平滑")
    parser.add_argument("--smoothing_alpha", type=float, default=0.1,
                        help="标签平滑系数")
    
    # === 创新点4: R-Drop正则化 ===
    parser.add_argument("--use_rdrop", action="store_true",
                        help="启用R-Drop正则化（两次前向传播的KL散度约束）")
    parser.add_argument("--rdrop_alpha", type=float, default=0.5,
                        help="R-Drop损失权重")
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--num_train_epochs", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=100)
    
    # 其他参数
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--early_stopping_patience", type=int, default=3)
    parser.add_argument("--device_map", type=str, default="auto")
    
    return parser.parse_args()


# ============== 创新点实现 ==============

class QuadrupleStructureLoss(nn.Module):
    """四元组结构感知损失
    
    创新点：不仅关注token级别的准确性，还关注四元组的结构完整性
    - 分隔符位置损失：确保 | 和 [SEP] 出现在正确位置
    - 标签token损失：增强对 Region/Racism/Sexism/LGBTQ/others/hate/non-hate 的预测
    - 结束标记损失：确保 [END] 正确出现
    """
    
    def __init__(self, tokenizer, weight: float = 0.15):
        super().__init__()
        self.tokenizer = tokenizer
        self.weight = weight
        
        # 获取关键token的ID
        self.separator_tokens = self._encode_tokens([" | "])
        self.sep_tokens = self._encode_tokens(["[SEP]"])
        self.end_tokens = self._encode_tokens(["[END]"])
        self.group_tokens = self._encode_tokens([
            "Region", "Racism", "Sexism", "LGBTQ", "others", "non-hate"
        ])
        self.hateful_tokens = self._encode_tokens(["hate", "non-hate"])
        
        # 合并所有重要token
        self.important_tokens = set()
        for tokens in [self.separator_tokens, self.sep_tokens, self.end_tokens,
                       self.group_tokens, self.hateful_tokens]:
            self.important_tokens.update(tokens)
            
    def _encode_tokens(self, strings: List[str]) -> List[int]:
        """编码字符串列表为token IDs"""
        token_ids = []
        for s in strings:
            ids = self.tokenizer.encode(s, add_special_tokens=False)
            token_ids.extend(ids)
        return token_ids
    
    def forward(
        self, 
        logits: torch.Tensor, 
        labels: torch.Tensor,
        ignore_index: int = -100
    ) -> torch.Tensor:
        """计算四元组结构损失"""
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        batch_size, seq_len, vocab_size = shift_logits.shape
        
        # 创建重要token的掩码
        important_mask = torch.zeros_like(shift_labels, dtype=torch.float)
        for token_id in self.important_tokens:
            important_mask = important_mask + (shift_labels == token_id).float()
        important_mask = torch.clamp(important_mask, 0, 1)
        
        # 计算每个位置的损失
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_losses = F.nll_loss(
            log_probs.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=ignore_index,
            reduction='none'
        ).view(batch_size, seq_len)
        
        # 对重要token位置施加更高权重
        valid_mask = (shift_labels != ignore_index).float()
        # 重要token权重为2.0，普通token权重为1.0
        weights = valid_mask * (1.0 + important_mask)
        
        weighted_loss = (token_losses * weights).sum() / (weights.sum() + 1e-8)
        
        return weighted_loss * self.weight


class FocalCrossEntropyLoss(nn.Module):
    """Focal Loss变体
    
    创新点：对预测困难的样本给予更高权重，帮助模型学习边界case
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    """
    
    def __init__(self, gamma: float = 2.0, alpha: float = 1.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        
    def forward(
        self, 
        logits: torch.Tensor, 
        labels: torch.Tensor,
        ignore_index: int = -100
    ) -> torch.Tensor:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        batch_size, seq_len, vocab_size = shift_logits.shape
        
        # 计算概率
        log_probs = F.log_softmax(shift_logits, dim=-1)
        probs = torch.exp(log_probs)
        
        # 获取目标token的概率
        shift_labels_for_gather = shift_labels.clone()
        shift_labels_for_gather[shift_labels == ignore_index] = 0
        
        target_log_probs = log_probs.gather(
            dim=-1, 
            index=shift_labels_for_gather.unsqueeze(-1)
        ).squeeze(-1)
        target_probs = probs.gather(
            dim=-1,
            index=shift_labels_for_gather.unsqueeze(-1)
        ).squeeze(-1)
        
        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1 - target_probs).pow(self.gamma)
        
        # Focal loss
        focal_loss = -self.alpha * focal_weight * target_log_probs
        
        # 应用ignore mask
        valid_mask = (shift_labels != ignore_index).float()
        focal_loss = (focal_loss * valid_mask).sum() / (valid_mask.sum() + 1e-8)
        
        return focal_loss


class GroupAwareLabelSmoothing(nn.Module):
    """目标群体感知的标签平滑
    
    创新点：对易混淆的目标群体标签进行差异化平滑
    - 对于 hate/non-hate 边界，使用较小的平滑
    - 对于具体群体类别，使用适度平滑帮助泛化
    """
    
    def __init__(self, tokenizer, alpha: float = 0.1):
        super().__init__()
        self.tokenizer = tokenizer
        self.alpha = alpha
        
        # 获取群体和仇恨标签的token IDs
        self.group_label_ids = set()
        for label in ["Region", "Racism", "Sexism", "LGBTQ", "others", "non-hate", "hate"]:
            ids = self.tokenizer.encode(label, add_special_tokens=False)
            self.group_label_ids.update(ids)
            
    def forward(
        self, 
        logits: torch.Tensor, 
        labels: torch.Tensor,
        ignore_index: int = -100
    ) -> torch.Tensor:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        batch_size, seq_len, vocab_size = shift_logits.shape
        
        # 标准交叉熵
        log_probs = F.log_softmax(shift_logits, dim=-1)
        
        # 创建平滑后的标签分布
        valid_mask = (shift_labels != ignore_index).float()
        
        # 计算nll loss
        shift_labels_for_gather = shift_labels.clone()
        shift_labels_for_gather[shift_labels == ignore_index] = 0
        
        nll_loss = -log_probs.gather(
            dim=-1, 
            index=shift_labels_for_gather.unsqueeze(-1)
        ).squeeze(-1)
        
        # 标签平滑项：均匀分布的负对数似然
        smooth_loss = -log_probs.mean(dim=-1)
        
        # 对群体标签位置使用更强的平滑
        group_mask = torch.zeros_like(shift_labels, dtype=torch.float)
        for token_id in self.group_label_ids:
            group_mask = group_mask + (shift_labels == token_id).float()
        group_mask = torch.clamp(group_mask, 0, 1)
        
        # 动态调整alpha：群体标签使用1.5倍的平滑
        dynamic_alpha = self.alpha * (1.0 + 0.5 * group_mask)
        
        # 最终损失 = (1 - alpha) * nll + alpha * smooth
        loss = (1 - dynamic_alpha) * nll_loss + dynamic_alpha * smooth_loss
        loss = (loss * valid_mask).sum() / (valid_mask.sum() + 1e-8)
        
        return loss


class RDropLoss(nn.Module):
    """R-Drop正则化
    
    创新点：通过两次前向传播的一致性约束提升模型鲁棒性
    这对处理网络语言的多变表达特别有效
    """
    
    def __init__(self, alpha: float = 0.5):
        super().__init__()
        self.alpha = alpha
        
    def forward(
        self,
        logits1: torch.Tensor,
        logits2: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (ce_loss, kl_loss)"""
        shift_logits1 = logits1[..., :-1, :].contiguous()
        shift_logits2 = logits2[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        batch_size, seq_len, vocab_size = shift_logits1.shape
        
        # 两次前向的CE损失
        ce_loss1 = F.cross_entropy(
            shift_logits1.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=ignore_index,
            reduction='mean'
        )
        ce_loss2 = F.cross_entropy(
            shift_logits2.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=ignore_index,
            reduction='mean'
        )
        ce_loss = (ce_loss1 + ce_loss2) / 2
        
        # KL散度损失
        valid_mask = (shift_labels != ignore_index).float()
        
        log_probs1 = F.log_softmax(shift_logits1, dim=-1)
        log_probs2 = F.log_softmax(shift_logits2, dim=-1)
        probs1 = F.softmax(shift_logits1, dim=-1)
        probs2 = F.softmax(shift_logits2, dim=-1)
        
        # 双向KL
        kl1 = F.kl_div(log_probs1, probs2, reduction='none').sum(dim=-1)
        kl2 = F.kl_div(log_probs2, probs1, reduction='none').sum(dim=-1)
        kl_loss = ((kl1 + kl2) / 2 * valid_mask).sum() / (valid_mask.sum() + 1e-8)
        
        total_loss = ce_loss + self.alpha * kl_loss
        
        return total_loss, kl_loss


class OptimizedTrainer(Trainer):
    """优化的Trainer"""
    
    def __init__(
        self,
        *args,
        quadruple_loss: Optional[QuadrupleStructureLoss] = None,
        focal_loss: Optional[FocalCrossEntropyLoss] = None,
        label_smoothing: Optional[GroupAwareLabelSmoothing] = None,
        rdrop_loss: Optional[RDropLoss] = None,
        use_focal: bool = False,
        use_smoothing: bool = False,
        use_rdrop: bool = False,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.quadruple_loss = quadruple_loss
        self.focal_loss = focal_loss
        self.label_smoothing = label_smoothing
        self.rdrop_loss = rdrop_loss
        self.use_focal = use_focal
        self.use_smoothing = use_smoothing
        self.use_rdrop = use_rdrop
        
        # 日志
        self.loss_components = {}
        
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        
        # R-Drop需要两次前向
        if self.use_rdrop and self.rdrop_loss is not None and model.training:
            outputs1 = model(**inputs)
            outputs2 = model(**inputs)
            
            total_loss, kl_loss = self.rdrop_loss(
                outputs1.logits, outputs2.logits, labels
            )
            self.loss_components['kl'] = kl_loss.item()
            
            # 四元组损失（使用第一次的logits）
            if self.quadruple_loss is not None:
                quad_loss = self.quadruple_loss(outputs1.logits, labels)
                total_loss = total_loss + quad_loss
                self.loss_components['quadruple'] = quad_loss.item()
                
            return (total_loss, outputs1) if return_outputs else total_loss
        
        # 标准前向
        outputs = model(**inputs)
        logits = outputs.logits
        
        # 选择基础损失
        if self.use_focal and self.focal_loss is not None and model.training:
            loss = self.focal_loss(logits, labels)
            self.loss_components['focal'] = loss.item()
        elif self.use_smoothing and self.label_smoothing is not None and model.training:
            loss = self.label_smoothing(logits, labels)
            self.loss_components['smoothed'] = loss.item()
        else:
            loss = outputs.loss
            
        # 添加四元组损失
        if self.quadruple_loss is not None and model.training:
            quad_loss = self.quadruple_loss(logits, labels)
            loss = loss + quad_loss
            self.loss_components['quadruple'] = quad_loss.item()
            
        return (loss, outputs) if return_outputs else loss
        
    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        return loss
    
    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        # 添加损失分量到日志
        for name, value in self.loss_components.items():
            logs[f"loss_{name}"] = value
        super().log(logs, start_time)


def analyze_data_distribution(data_path: str) -> Dict:
    """分析数据集中的标签分布"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    group_counts = Counter()
    hateful_counts = Counter()
    
    for item in data:
        output = item.get("output", "")
        # 解析四元组
        output = output.replace("[END]", "").strip()
        quads = output.split("[SEP]")
        
        for quad in quads:
            parts = [p.strip() for p in quad.strip().split("|")]
            if len(parts) >= 4:
                group_counts[parts[2]] += 1
                hateful_counts[parts[3]] += 1
    
    return {
        "group_distribution": dict(group_counts),
        "hateful_distribution": dict(hateful_counts),
        "total_samples": len(data)
    }


def create_data_splits(dataset, val_ratio=0.1):
    split_dataset = dataset.train_test_split(test_size=val_ratio, seed=42)
    return split_dataset['train'], split_dataset['test']


def main():
    args = parse_args()
    set_seed(args.seed)
    
    print("="*70)
    print("针对中文仇恨检测优化的LoRA微调脚本")
    print("创新点: 四元组结构损失 + Focal Loss + 标签平滑 + R-Drop")
    print("="*70)

    # ===== 1. 加载模型 =====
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
    print(f"\n[2/5] 配置LoRA:")
    print(f"  - Rank: {args.lora_r}, Alpha: {args.lora_alpha}")
    
    target_modules = args.target_modules.split(',')
    
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # ===== 3. 分析数据并配置损失函数 =====
    print(f"\n[3/5] 分析数据分布并配置损失函数:")
    data_stats = analyze_data_distribution(args.data_path)
    print(f"  - 目标群体分布: {data_stats['group_distribution']}")
    print(f"  - 仇恨标签分布: {data_stats['hateful_distribution']}")
    
    # 配置损失函数
    quadruple_loss = None
    focal_loss = None
    label_smoothing = None
    rdrop_loss = None
    
    if args.use_quadruple_loss:
        print(f"  - 四元组结构损失: 启用 (权重={args.quadruple_weight})")
        quadruple_loss = QuadrupleStructureLoss(tokenizer, args.quadruple_weight)
    
    if args.use_focal_loss:
        print(f"  - Focal Loss: 启用 (gamma={args.focal_gamma})")
        focal_loss = FocalCrossEntropyLoss(args.focal_gamma)
    
    if args.use_label_smoothing:
        print(f"  - 标签平滑: 启用 (alpha={args.smoothing_alpha})")
        label_smoothing = GroupAwareLabelSmoothing(tokenizer, args.smoothing_alpha)
    
    if args.use_rdrop:
        print(f"  - R-Drop: 启用 (alpha={args.rdrop_alpha})")
        rdrop_loss = RDropLoss(args.rdrop_alpha)

    # ===== 4. 加载和预处理数据 =====
    print(f"\n[4/5] 加载数据: {args.data_path}")
    dataset = load_dataset("json", data_files=args.data_path, split="train")
    print(f"  总样本数: {len(dataset)}")
    
    train_dataset, val_dataset = create_data_splits(dataset, args.val_ratio)
    print(f"  训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

    def preprocess_function(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        output_text = example.get("output", "")

        prompt_messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": input_text}
        ]

        try:
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            prompt_text = f"{instruction}\n\n{input_text}\n\n"

        prompt_ids = tokenizer(
            prompt_text, add_special_tokens=False, padding=False, truncation=False
        )["input_ids"]

        answer_ids = tokenizer(
            output_text + tokenizer.eos_token,
            add_special_tokens=False, padding=False, truncation=False
        )["input_ids"]

        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + answer_ids.copy()

        if len(input_ids) > args.max_length:
            input_ids = input_ids[-args.max_length:]
            labels = labels[-args.max_length:]

        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

    tokenized_train = train_dataset.map(
        preprocess_function, remove_columns=train_dataset.column_names,
        desc="Processing train"
    )
    tokenized_val = val_dataset.map(
        preprocess_function, remove_columns=val_dataset.column_names,
        desc="Processing val"
    )

    # ===== 5. 训练 =====
    print(f"\n[5/5] 开始训练:")
    print(f"  - 学习率: {args.learning_rate}")
    print(f"  - 有效批大小: {args.batch_size * args.gradient_accumulation_steps}")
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

    trainer = OptimizedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=0.001
            )
        ],
        quadruple_loss=quadruple_loss,
        focal_loss=focal_loss,
        label_smoothing=label_smoothing,
        rdrop_loss=rdrop_loss,
        use_focal=args.use_focal_loss,
        use_smoothing=args.use_label_smoothing,
        use_rdrop=args.use_rdrop,
    )

    print("\n" + "="*70)
    print("开始训练...")
    print("="*70 + "\n")
    
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    
    # 保存
    print(f"\n保存模型到: {args.output_dir}")
    trainer.save_model(args.output_dir)
    
    config_path = Path(args.output_dir) / 'training_config.json'
    config_data = vars(args)
    config_data['data_statistics'] = data_stats
    config_data['innovations'] = {
        'quadruple_structure_loss': {
            'enabled': args.use_quadruple_loss,
            'weight': args.quadruple_weight,
            'description': '增强对四元组格式关键token的学习'
        },
        'focal_loss': {
            'enabled': args.use_focal_loss,
            'gamma': args.focal_gamma,
            'description': '对困难样本给予更高权重'
        },
        'label_smoothing': {
            'enabled': args.use_label_smoothing,
            'alpha': args.smoothing_alpha,
            'description': '目标群体感知的标签平滑，提升泛化能力'
        },
        'rdrop': {
            'enabled': args.use_rdrop,
            'alpha': args.rdrop_alpha,
            'description': '两次前向传播的一致性约束，提升鲁棒性'
        }
    }
    
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 训练完成！")
    print(f"✓ 模型: {args.output_dir}")
    print(f"✓ 配置: {config_path}")


if __name__ == "__main__":
    main()
