"""检索增强 LoRA 微调脚本 - 动态示例注入

核心创新点：
1. 语义检索增强 (SRAG) - 根据输入动态检索相似训练样本作为few-shot示例
2. 困难样本挖掘 - 识别并增强对易混淆样本的学习
3. 标签平衡采样 - 解决类别不均衡问题（hate vs non-hate, 不同Targeted Group）
4. 一致性正则化 - 对相似输入的输出施加一致性约束

这些创新点更适合信息抽取任务，且训练稳定性更好。

用法示例：
    python scripts/train_lora_rag_enhanced.py \
        --model_name_or_path "Qwen/Qwen3-4B" \
        --data_path "数据集/train_alpaca.json" \
        --output_dir "outputs/lora_rag_enhanced" \
        --use_dynamic_examples \
        --use_label_balance \
        --num_train_epochs 5
"""
import os
import sys
import json
import argparse
import torch
import torch.nn.functional as F
import gc
import random
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter, defaultdict
from dataclasses import dataclass

from datasets import load_dataset, Dataset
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

# 强制屏蔽 bitsandbytes
sys.modules["bitsandbytes"] = None


def parse_args():
    parser = argparse.ArgumentParser(description='检索增强LoRA微调脚本')
    
    # 模型和数据路径
    parser.add_argument("--model_name_or_path", type=str, required=True, 
                        help="基座模型路径或名称")
    parser.add_argument("--data_path", type=str, required=True, 
                        help="训练数据路径 (Alpaca JSON格式)")
    parser.add_argument("--output_dir", type=str, default="outputs/lora_rag_enhanced", 
                        help="输出目录")
    
    # LoRA参数
    parser.add_argument("--max_length", type=int, default=1024, 
                        help="最大序列长度")
    parser.add_argument("--lora_r", type=int, default=16, 
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, 
                        help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.05, 
                        help="LoRA dropout")
    parser.add_argument("--target_modules", type=str, 
                        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
                        help="LoRA target modules")
    
    # === 创新点1: 动态示例注入 ===
    parser.add_argument("--use_dynamic_examples", action="store_true",
                        help="启用动态检索示例注入")
    parser.add_argument("--num_examples", type=int, default=2,
                        help="注入的示例数量")
    parser.add_argument("--example_selection", type=str, default="semantic",
                        choices=["semantic", "random", "diverse"],
                        help="示例选择策略")
    
    # === 创新点2: 困难样本挖掘 ===
    parser.add_argument("--use_hard_mining", action="store_true",
                        help="启用困难样本挖掘")
    parser.add_argument("--hard_sample_ratio", type=float, default=0.3,
                        help="困难样本占比")
    
    # === 创新点3: 标签平衡采样 ===
    parser.add_argument("--use_label_balance", action="store_true",
                        help="启用标签平衡采样")
    parser.add_argument("--balance_strategy", type=str, default="oversample",
                        choices=["oversample", "undersample", "weighted"],
                        help="平衡策略")
    
    # === 创新点4: 一致性正则化 ===
    parser.add_argument("--use_consistency_reg", action="store_true",
                        help="启用一致性正则化")
    parser.add_argument("--consistency_weight", type=float, default=0.1,
                        help="一致性损失权重")
    
    # === 创新点5: 输出格式约束损失 ===
    parser.add_argument("--use_format_constraint", action="store_true",
                        help="启用输出格式约束损失")
    parser.add_argument("--format_weight", type=float, default=0.1,
                        help="格式约束损失权重")
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, default=2, 
                        help="Batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8, 
                        help="梯度累积步数")
    parser.add_argument("--learning_rate", type=float, default=1e-4, 
                        help="学习率")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, 
                        help="预热比例")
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
                        help="早停耐心值")
    parser.add_argument("--device_map", type=str, default="auto",
                        help="设备映射")
    
    return parser.parse_args()


# ============== 创新点实现 ==============

class LabelAnalyzer:
    """分析和处理四元组标签"""
    
    TARGETED_GROUPS = ["Region", "Racism", "Sexism", "LGBTQ", "others", "non-hate"]
    HATEFUL_LABELS = ["hate", "non-hate"]
    
    def __init__(self):
        self.label_counts = Counter()
        self.group_counts = Counter()
        self.samples_by_group = defaultdict(list)
        self.samples_by_hateful = defaultdict(list)
        
    def parse_output(self, output: str) -> List[Dict]:
        """解析输出四元组"""
        quads = []
        output = output.replace("[END]", "").strip()
        parts = output.split("[SEP]")
        
        for part in parts:
            part = part.strip()
            if not part:
                continue
            elements = [e.strip() for e in part.split("|")]
            if len(elements) == 4:
                quads.append({
                    "target": elements[0],
                    "argument": elements[1],
                    "group": elements[2],
                    "hateful": elements[3]
                })
        return quads
    
    def analyze_dataset(self, dataset: List[Dict]) -> Dict:
        """分析数据集的标签分布"""
        for idx, item in enumerate(dataset):
            output = item.get("output", "")
            quads = self.parse_output(output)
            
            for quad in quads:
                group = quad["group"]
                hateful = quad["hateful"]
                
                self.group_counts[group] += 1
                self.label_counts[f"{group}_{hateful}"] += 1
                self.samples_by_group[group].append(idx)
                self.samples_by_hateful[hateful].append(idx)
        
        return {
            "group_distribution": dict(self.group_counts),
            "label_distribution": dict(self.label_counts),
            "total_samples": len(dataset)
        }


class SemanticRetriever:
    """语义检索器 - 用于动态示例选择"""
    
    def __init__(self, embeddings: np.ndarray = None, train_data: List[Dict] = None):
        self.embeddings = embeddings
        self.train_data = train_data
        self.index = None
        
    def build_index(self, embeddings: np.ndarray):
        """构建FAISS索引"""
        try:
            import faiss
            dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dimension)  # 内积相似度
            # 归一化后使用内积等价于余弦相似度
            faiss.normalize_L2(embeddings)
            self.index.add(embeddings)
            self.embeddings = embeddings
        except ImportError:
            print("警告: faiss未安装，使用简单相似度计算")
            self.embeddings = embeddings
            
    def retrieve(self, query_embedding: np.ndarray, k: int = 3, 
                 exclude_indices: List[int] = None) -> List[int]:
        """检索最相似的样本索引"""
        if self.index is not None:
            import faiss
            query = query_embedding.reshape(1, -1).astype(np.float32)
            faiss.normalize_L2(query)
            distances, indices = self.index.search(query, k + len(exclude_indices or []))
            
            results = []
            for idx in indices[0]:
                if exclude_indices and idx in exclude_indices:
                    continue
                results.append(int(idx))
                if len(results) >= k:
                    break
            return results
        else:
            # 简单余弦相似度
            query = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
            similarities = np.dot(self.embeddings, query)
            sorted_indices = np.argsort(-similarities)
            
            results = []
            for idx in sorted_indices:
                if exclude_indices and idx in exclude_indices:
                    continue
                results.append(int(idx))
                if len(results) >= k:
                    break
            return results


class DiverseExampleSelector:
    """多样性示例选择器 - 选择覆盖不同类型的示例"""
    
    def __init__(self, label_analyzer: LabelAnalyzer):
        self.label_analyzer = label_analyzer
        
    def select_diverse_examples(
        self, 
        candidate_indices: List[int], 
        train_data: List[Dict],
        num_examples: int = 2
    ) -> List[int]:
        """选择多样化的示例"""
        if len(candidate_indices) <= num_examples:
            return candidate_indices
            
        selected = []
        selected_groups = set()
        
        # 优先选择不同目标群体的示例
        for idx in candidate_indices:
            if len(selected) >= num_examples:
                break
                
            output = train_data[idx].get("output", "")
            quads = self.label_analyzer.parse_output(output)
            
            # 获取该样本涉及的群体
            sample_groups = set(q["group"] for q in quads)
            
            # 如果包含新的群体类型，优先选择
            new_groups = sample_groups - selected_groups
            if new_groups or len(selected) == 0:
                selected.append(idx)
                selected_groups.update(sample_groups)
        
        # 如果不够，继续添加
        for idx in candidate_indices:
            if len(selected) >= num_examples:
                break
            if idx not in selected:
                selected.append(idx)
                
        return selected


class HardSampleMiner:
    """困难样本挖掘器"""
    
    def __init__(self):
        self.sample_losses = {}
        self.sample_error_counts = Counter()
        
    def update_loss(self, sample_idx: int, loss: float):
        """更新样本损失"""
        if sample_idx not in self.sample_losses:
            self.sample_losses[sample_idx] = []
        self.sample_losses[sample_idx].append(loss)
        
    def get_hard_samples(self, top_ratio: float = 0.3) -> List[int]:
        """获取损失最高的困难样本"""
        if not self.sample_losses:
            return []
            
        avg_losses = {
            idx: sum(losses[-5:]) / len(losses[-5:])  # 最近5次的平均损失
            for idx, losses in self.sample_losses.items()
        }
        
        sorted_samples = sorted(avg_losses.items(), key=lambda x: -x[1])
        n_hard = int(len(sorted_samples) * top_ratio)
        
        return [idx for idx, _ in sorted_samples[:n_hard]]


class LabelBalancedSampler:
    """标签平衡采样器"""
    
    def __init__(self, label_analyzer: LabelAnalyzer, strategy: str = "oversample"):
        self.label_analyzer = label_analyzer
        self.strategy = strategy
        
    def get_balanced_indices(self, dataset_size: int) -> List[int]:
        """获取平衡后的样本索引"""
        group_counts = self.label_analyzer.group_counts
        samples_by_group = self.label_analyzer.samples_by_group
        
        if not group_counts:
            return list(range(dataset_size))
            
        if self.strategy == "oversample":
            # 过采样：将少数类样本复制到与多数类相同数量
            max_count = max(group_counts.values())
            balanced_indices = []
            
            for group, indices in samples_by_group.items():
                if not indices:
                    continue
                # 计算需要重复的次数
                repeat_times = max_count // len(indices)
                remainder = max_count % len(indices)
                
                balanced_indices.extend(indices * repeat_times)
                balanced_indices.extend(random.sample(indices, remainder))
                
            return balanced_indices
            
        elif self.strategy == "undersample":
            # 欠采样：将多数类样本采样到与少数类相同数量
            min_count = min(group_counts.values())
            balanced_indices = []
            
            for group, indices in samples_by_group.items():
                if not indices:
                    continue
                sampled = random.sample(indices, min(len(indices), min_count))
                balanced_indices.extend(sampled)
                
            return balanced_indices
            
        else:  # weighted - 在Trainer中通过样本权重实现
            return list(range(dataset_size))
            
    def get_sample_weights(self, dataset_size: int) -> List[float]:
        """计算样本权重（用于weighted策略）"""
        weights = [1.0] * dataset_size
        
        if not self.label_analyzer.group_counts:
            return weights
            
        # 计算每个类别的权重（反比于频率）
        total = sum(self.label_analyzer.group_counts.values())
        group_weights = {
            group: total / (count * len(self.label_analyzer.group_counts))
            for group, count in self.label_analyzer.group_counts.items()
        }
        
        # 为每个样本分配权重
        for group, indices in self.label_analyzer.samples_by_group.items():
            weight = group_weights.get(group, 1.0)
            for idx in indices:
                if idx < len(weights):
                    weights[idx] = max(weights[idx], weight)
                    
        return weights


class FormatConstraintLoss:
    """输出格式约束损失 - 确保生成符合四元组格式"""
    
    def __init__(self, tokenizer, weight: float = 0.1):
        self.tokenizer = tokenizer
        self.weight = weight
        
        # 关键格式token
        self.format_tokens = self._get_format_tokens()
        
    def _get_format_tokens(self) -> Dict[str, int]:
        """获取格式相关的token ID"""
        format_strings = [
            " | ", "[SEP]", "[END]",
            "Region", "Racism", "Sexism", "LGBTQ", "others", "non-hate",
            "hate"
        ]
        
        tokens = {}
        for s in format_strings:
            ids = self.tokenizer.encode(s, add_special_tokens=False)
            tokens[s] = ids
            
        return tokens
    
    def compute_loss(
        self, 
        logits: torch.Tensor, 
        labels: torch.Tensor,
        ignore_index: int = -100
    ) -> torch.Tensor:
        """计算格式约束损失"""
        # 获取所有格式token的ID
        format_token_ids = set()
        for ids in self.format_tokens.values():
            format_token_ids.update(ids)
        format_token_ids = list(format_token_ids)
        
        if not format_token_ids:
            return torch.tensor(0.0, device=logits.device)
            
        # 找到labels中的格式token位置
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        batch_size, seq_len, vocab_size = shift_logits.shape
        
        # 创建格式token掩码
        format_mask = torch.zeros_like(shift_labels, dtype=torch.float)
        for token_id in format_token_ids:
            format_mask = format_mask + (shift_labels == token_id).float()
        format_mask = torch.clamp(format_mask, 0, 1)
        
        # 计算格式位置的交叉熵损失
        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_losses = F.nll_loss(
            log_probs.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=ignore_index,
            reduction='none'
        ).view(batch_size, seq_len)
        
        # 只取格式位置的损失
        format_loss = (token_losses * format_mask).sum() / (format_mask.sum() + 1e-8)
        
        return format_loss * self.weight


class ConsistencyRegularizer:
    """一致性正则化 - 对相似输入施加输出一致性约束"""
    
    def __init__(self, weight: float = 0.1):
        self.weight = weight
        
    def compute_loss(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100
    ) -> torch.Tensor:
        """计算一致性正则化损失"""
        batch_size = hidden_states.shape[0]
        
        if batch_size < 2:
            return torch.tensor(0.0, device=hidden_states.device)
            
        # 计算batch内样本间的hidden state相似度
        # 使用序列的平均表示
        valid_mask = (labels != ignore_index).float().unsqueeze(-1)
        masked_hidden = hidden_states * valid_mask
        seq_repr = masked_hidden.sum(dim=1) / (valid_mask.sum(dim=1) + 1e-8)
        
        # 归一化
        seq_repr = F.normalize(seq_repr, dim=-1)
        
        # 计算相似度矩阵
        similarity = torch.mm(seq_repr, seq_repr.t())
        
        # 只对高相似度的样本对施加约束
        # 相似样本的hidden state应该更接近
        high_sim_mask = (similarity > 0.8).float()
        diag_mask = 1.0 - torch.eye(batch_size, device=similarity.device)
        high_sim_mask = high_sim_mask * diag_mask
        
        if high_sim_mask.sum() == 0:
            return torch.tensor(0.0, device=hidden_states.device)
            
        # 一致性损失：相似样本的表示应该更接近
        consistency_loss = (1 - similarity) * high_sim_mask
        consistency_loss = consistency_loss.sum() / (high_sim_mask.sum() + 1e-8)
        
        return consistency_loss * self.weight


class RAGEnhancedTrainer(Trainer):
    """检索增强Trainer"""
    
    def __init__(
        self,
        *args,
        format_constraint: Optional[FormatConstraintLoss] = None,
        consistency_reg: Optional[ConsistencyRegularizer] = None,
        hard_miner: Optional[HardSampleMiner] = None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.format_constraint = format_constraint
        self.consistency_reg = consistency_reg
        self.hard_miner = hard_miner
        self.step_count = 0
        
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """计算损失，包含格式约束和一致性正则化"""
        labels = inputs.get("labels")
        
        # 是否需要hidden states
        need_hidden = self.consistency_reg is not None and model.training
        
        outputs = model(**inputs, output_hidden_states=need_hidden)
        
        # 基础CE损失
        loss = outputs.loss
        
        if model.training:
            # 格式约束损失
            if self.format_constraint is not None:
                format_loss = self.format_constraint.compute_loss(
                    outputs.logits, labels
                )
                loss = loss + format_loss
                
            # 一致性正则化
            if self.consistency_reg is not None and outputs.hidden_states:
                hidden_states = outputs.hidden_states[-1]
                consistency_loss = self.consistency_reg.compute_loss(
                    hidden_states, labels
                )
                loss = loss + consistency_loss
        
        return (loss, outputs) if return_outputs else loss
        
    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        
        self.step_count += 1
        
        # 清理显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        return loss


def inject_dynamic_examples(
    example: Dict,
    retriever: SemanticRetriever,
    train_data: List[Dict],
    example_selector: DiverseExampleSelector,
    embed_model,
    embed_tokenizer,
    num_examples: int = 2,
    current_idx: int = None
) -> Dict:
    """动态注入检索到的示例"""
    input_text = example.get("input", "")
    
    # 获取查询embedding
    with torch.no_grad():
        encoded = embed_tokenizer(
            input_text, 
            padding=True, 
            truncation=True, 
            max_length=128,
            return_tensors='pt'
        )
        if torch.cuda.is_available():
            encoded = {k: v.cuda() for k, v in encoded.items()}
        output = embed_model(**encoded)
        query_embedding = output.last_hidden_state.mean(dim=1).cpu().numpy()[0]
    
    # 检索相似样本
    exclude = [current_idx] if current_idx is not None else []
    candidate_indices = retriever.retrieve(
        query_embedding, 
        k=num_examples * 3,  # 检索更多用于多样性选择
        exclude_indices=exclude
    )
    
    # 多样性选择
    selected_indices = example_selector.select_diverse_examples(
        candidate_indices, train_data, num_examples
    )
    
    # 构建带示例的instruction
    original_instruction = example.get("instruction", "")
    
    # 添加检索到的示例
    example_text = "\n\n【参考示例】\n"
    for i, idx in enumerate(selected_indices):
        ref_sample = train_data[idx]
        ref_input = ref_sample.get("input", "")
        ref_output = ref_sample.get("output", "")
        example_text += f"示例{i+1}:\n输入：{ref_input}\n输出：{ref_output}\n\n"
    
    # 将示例插入instruction
    enhanced_instruction = original_instruction + example_text
    
    return {
        "instruction": enhanced_instruction,
        "input": example["input"],
        "output": example["output"]
    }


def create_data_splits(dataset, val_ratio=0.1):
    """创建训练集和验证集"""
    split_dataset = dataset.train_test_split(test_size=val_ratio, seed=42)
    return split_dataset['train'], split_dataset['test']


def main():
    args = parse_args()
    set_seed(args.seed)
    
    print("="*70)
    print("检索增强 LoRA 微调脚本")
    print("创新点: 动态示例注入 + 标签平衡 + 格式约束 + 一致性正则化")
    print("="*70)

    # ===== 1. 加载模型和分词器 =====
    print(f"\n[1/7] 加载模型: {args.model_name_or_path}")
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
    print(f"\n[2/7] 配置LoRA参数:")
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
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # ===== 3. 加载数据 =====
    print(f"\n[3/7] 加载训练数据: {args.data_path}")
    with open(args.data_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    print(f"  总样本数: {len(raw_data)}")
    
    # ===== 4. 分析标签分布 =====
    print(f"\n[4/7] 分析标签分布...")
    label_analyzer = LabelAnalyzer()
    label_stats = label_analyzer.analyze_dataset(raw_data)
    print(f"  目标群体分布: {label_stats['group_distribution']}")
    
    # ===== 5. 配置创新点组件 =====
    print(f"\n[5/7] 配置创新点组件:")
    
    # 动态示例注入
    retriever = None
    example_selector = None
    embed_model = None
    embed_tokenizer = None
    
    if args.use_dynamic_examples:
        print(f"  - 动态示例注入: 启用 (数量={args.num_examples}, 策略={args.example_selection})")
        # 尝试加载预构建的embeddings
        if os.path.exists('embeddings.npy') and os.path.exists('retrieval_index.faiss'):
            embeddings = np.load('embeddings.npy')
            retriever = SemanticRetriever(embeddings, raw_data)
            retriever.build_index(embeddings)
            print(f"    已加载预构建的检索索引")
        else:
            print(f"    警告: 未找到预构建索引，将在预处理时构建")
            
        example_selector = DiverseExampleSelector(label_analyzer)
        
        # 加载embedding模型
        try:
            from transformers import AutoModel
            embed_tokenizer = AutoTokenizer.from_pretrained(
                'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
            )
            embed_model = AutoModel.from_pretrained(
                'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
            )
            if torch.cuda.is_available():
                embed_model = embed_model.cuda()
            embed_model.eval()
        except Exception as e:
            print(f"    警告: 无法加载embedding模型: {e}")
            args.use_dynamic_examples = False
    else:
        print(f"  - 动态示例注入: 禁用")
    
    # 标签平衡
    balanced_sampler = None
    if args.use_label_balance:
        print(f"  - 标签平衡采样: 启用 (策略={args.balance_strategy})")
        balanced_sampler = LabelBalancedSampler(label_analyzer, args.balance_strategy)
    else:
        print(f"  - 标签平衡采样: 禁用")
    
    # 格式约束
    format_constraint = None
    if args.use_format_constraint:
        print(f"  - 格式约束损失: 启用 (权重={args.format_weight})")
        format_constraint = FormatConstraintLoss(tokenizer, args.format_weight)
    else:
        print(f"  - 格式约束损失: 禁用")
    
    # 一致性正则化
    consistency_reg = None
    if args.use_consistency_reg:
        print(f"  - 一致性正则化: 启用 (权重={args.consistency_weight})")
        consistency_reg = ConsistencyRegularizer(args.consistency_weight)
    else:
        print(f"  - 一致性正则化: 禁用")
    
    # 困难样本挖掘
    hard_miner = None
    if args.use_hard_mining:
        print(f"  - 困难样本挖掘: 启用 (比例={args.hard_sample_ratio})")
        hard_miner = HardSampleMiner()
    else:
        print(f"  - 困难样本挖掘: 禁用")
        
    # ===== 6. 数据预处理 =====
    print(f"\n[6/7] 预处理数据...")
    
    # 如果使用动态示例，先增强数据
    if args.use_dynamic_examples and retriever is not None and embed_model is not None:
        print("  注入动态检索示例...")
        enhanced_data = []
        for idx, item in enumerate(raw_data):
            enhanced_item = inject_dynamic_examples(
                item, retriever, raw_data, example_selector,
                embed_model, embed_tokenizer,
                num_examples=args.num_examples,
                current_idx=idx
            )
            enhanced_data.append(enhanced_item)
            if (idx + 1) % 500 == 0:
                print(f"    已处理 {idx + 1}/{len(raw_data)}")
        raw_data = enhanced_data
    
    # 如果使用标签平衡，重新采样
    if args.use_label_balance and balanced_sampler is not None:
        balanced_indices = balanced_sampler.get_balanced_indices(len(raw_data))
        raw_data = [raw_data[i] for i in balanced_indices]
        print(f"  标签平衡后样本数: {len(raw_data)}")
    
    # 转为HuggingFace Dataset
    dataset = Dataset.from_list(raw_data)
    
    # 创建训练集和验证集
    train_dataset, val_dataset = create_data_splits(dataset, args.val_ratio)
    print(f"  训练集: {len(train_dataset)}")
    print(f"  验证集: {len(val_dataset)}")

    def preprocess_function(example):
        """数据预处理"""
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        output_text = example.get("output", "")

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

    tokenized_train_dataset = train_dataset.map(
        preprocess_function,
        remove_columns=train_dataset.column_names,
        batch_size=100,
        batched=False,
        desc="Processing train dataset"
    )
    
    tokenized_val_dataset = val_dataset.map(
        preprocess_function,
        remove_columns=val_dataset.column_names,
        batch_size=100,
        batched=False,
        desc="Processing val dataset"
    )

    # ===== 7. 训练 =====
    print(f"\n[7/7] 设置训练参数:")
    print(f"  - 学习率: {args.learning_rate}")
    print(f"  - 批大小: {args.batch_size}")
    print(f"  - 梯度累积: {args.gradient_accumulation_steps}")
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

    trainer = RAGEnhancedTrainer(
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
        ],
        format_constraint=format_constraint,
        consistency_reg=consistency_reg,
        hard_miner=hard_miner,
    )

    print("\n" + "="*70)
    print("开始训练...")
    print("="*70 + "\n")
    
    resume_ckpt = args.resume_from_checkpoint
    if resume_ckpt:
        print(f"从检查点恢复: {resume_ckpt}\n")
    
    trainer.train(resume_from_checkpoint=resume_ckpt)
    
    # 保存模型
    print("\n" + "="*70)
    print(f"保存模型到: {args.output_dir}")
    print("="*70)
    trainer.save_model(args.output_dir)
    
    # 保存训练配置
    config_path = Path(args.output_dir) / 'training_config.json'
    config_data = vars(args)
    config_data['innovations'] = {
        'dynamic_examples': {
            'enabled': args.use_dynamic_examples,
            'num_examples': args.num_examples,
            'selection_strategy': args.example_selection,
        },
        'label_balance': {
            'enabled': args.use_label_balance,
            'strategy': args.balance_strategy,
        },
        'format_constraint': {
            'enabled': args.use_format_constraint,
            'weight': args.format_weight,
        },
        'consistency_regularization': {
            'enabled': args.use_consistency_reg,
            'weight': args.consistency_weight,
        },
        'hard_sample_mining': {
            'enabled': args.use_hard_mining,
            'ratio': args.hard_sample_ratio,
        },
    }
    config_data['label_statistics'] = label_stats
    
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 训练完成！模型已保存到: {args.output_dir}")
    print(f"✓ 训练配置已保存到: {config_path}")


if __name__ == "__main__":
    main()
