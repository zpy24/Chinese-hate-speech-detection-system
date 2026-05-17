# 训练和推理脚本使用说明

## 推荐新路线：结构约束 + 短指令 + 俚语知识增强

这一路线对应论文里的新贡献点：先把四元组输出规范成固定 schema，再用更短的任务指令训练，最后在训练和推理阶段注入中文隐式仇恨俚语知识，并对生成结果做格式校验/修复。

### 1. 生成规范化训练集

PowerShell 多行命令请用反引号（键盘左上角的 `）换行，不要用 bash 里的 `\`。

```powershell
# 短指令 + 多群体标签规范化
python scripts/build_schema_data.py `
    --input_file "数据集/train_augmented_instruction.json" `
    --output_file "数据集/train_schema_short.json"

# 短指令 + 俚语词表知识注入（推荐优先实验）
python scripts/build_schema_data.py `
    --input_file "数据集/train_augmented_instruction.json" `
    --output_file "数据集/train_schema_lexicon.json" `
    --use_lexicon
```

生成结果：

| 文件 | 说明 |
|------|------|
| `数据集/train_schema_short.json` | 短指令、规范化四元组训练集 |
| `数据集/train_schema_lexicon.json` | 在短指令基础上注入俚语知识的训练集 |
| `*.stats.json` | 数据清洗统计，包含四元组数、多群体样本数、词表命中数、格式问题数 |

当前已生成的统计：4800 条样本、5633 个四元组、534 个多群体四元组；俚语知识增强版命中 1830 条样本，格式问题数为 0。

如果想额外利用 `STATE-ToxiCN-main/data/train.json` 作为公开训练数据，可以生成 mixed 版本：

```powershell
python scripts/build_mixed_schema_data.py `
    --input_files "数据集/train_augmented_instruction.json" "STATE-ToxiCN-main/data/train.json" `
    --output_file "数据集/train_schema_mixed_lexicon.json" `
    --use_lexicon `
    --dedupe_by content_output
```

当前 mixed 版本为 7253 条样本、8610 个四元组、800 个多群体四元组。注意：如果你的测试集来自同一公开数据源，论文实验不能把测试标签混入训练；冲榜和论文实验要分开记录。

### 2. 用新训练集微调

```powershell
python scripts/train_lora_improved.py `
    --model_name_or_path "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen3-4B" `
    --data_path "数据集/train_schema_lexicon.json" `
    --output_dir "outputs/lora_schema_lexicon" `
    --lora_r 16 `
    --num_train_epochs 5 `
    --batch_size 2 `
    --learning_rate 5e-5 `
    --max_length 1024
```

建议先跑 `train_schema_lexicon.json`，再用 `train_schema_short.json` 做消融实验，这样论文里可以直接比较“无知识注入”和“有知识注入”的差异。

如果当前得分只有 0.31 左右，优先尝试两个训练配置：

```powershell
# 稳定版：更低学习率，训练更久，关闭早停
python scripts/train_lora_improved.py `
    --model_name_or_path "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen3-4B" `
    --data_path "数据集/train_schema_lexicon.json" `
    --output_dir "outputs/lora_schema_lr2e-5_ep10" `
    --lora_r 16 `
    --num_train_epochs 10 `
    --batch_size 2 `
    --learning_rate 2e-5 `
    --max_length 1024 `
    --early_stopping_patience 999

# 数据增强版：使用 mixed 训练集
python scripts/train_lora_improved.py `
    --model_name_or_path "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen3-4B" `
    --data_path "数据集/train_schema_mixed_lexicon.json" `
    --output_dir "outputs/lora_schema_mixed_lr2e-5_ep10" `
    --lora_r 16 `
    --num_train_epochs 10 `
    --batch_size 2 `
    --learning_rate 2e-5 `
    --max_length 1024 `
    --early_stopping_patience 999
```

### 3. 结构约束推理

```powershell
python scripts/predict_schema.py `
    --base_model "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen3-4B" `
    --lora_path "outputs/lora_schema_lexicon" `
    --test_file "数据集/test1.json" `
    --output_file "outputs/test1_schema_lexicon.txt" `
    --raw_output_file "outputs/test1_schema_lexicon_raw.txt"
```

`predict_schema.py` 默认会：

- 使用短 system prompt；
- 根据 `STATE-ToxiCN-main/data/annotated lexicon.json` 检索输入中的中文隐式仇恨俚语；
- 用确定性解码生成四元组；
- 自动修复 `[END]`、字段数、类别标签、`hate/non-hate` 等格式问题。

如果只想做无知识注入推理：

```powershell
python scripts/predict_schema.py `
    --base_model "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen3-4B" `
    --lora_path "outputs/lora_schema_short" `
    --test_file "数据集/test1.json" `
    --output_file "outputs/test1_schema_short.txt" `
    --no-use_lexicon
```

### 4. 修复已有预测文件

```powershell
python scripts/repair_predictions.py `
    --input_file "outputs/NLP-20231301071-7(0.3165).txt" `
    --output_file "outputs/NLP-20231301071-7_repaired_schema.txt" `
    --test_file "数据集/test1.json"
```

这一步适合对旧模型输出做统一后处理，便于比较“仅修复格式”能带来多少提升。

### 5. 按官方指标做后处理

官方 soft matching 仍要求 `Targeted Group` 和 `Hateful` 完全一致，hard matching 还要求整个四元组完全一致。推理后建议再跑一次：

```powershell
python scripts/postprocess_predictions.py `
    --pred_file "outputs/test1_schema_lexicon.txt" `
    --test_file "数据集/test1.json" `
    --output_file "outputs/test1_schema_lexicon_post.txt" `
    --group_reference_file "数据集/train_augmented_instruction.json"
```

这个脚本会保留训练集中更常见的多群体标签顺序，例如 `Sexism, Racism`，并把 target/argument 尽量贴回原评论中的原始子串。

### 6. 本地验证评分

如果你有带 `output` 的验证文件，可以用：

```powershell
python scripts/evaluate_quadruples.py `
    --gold_file "数据集/valid.json" `
    --pred_file "outputs/valid_predictions_post.txt"
```

输出会同时给 hard F1、soft F1 和两者平均分。

### 7. 多模型投票集成

分别训练不同学习率或不同 seed 的模型后，可以先各自推理并后处理，再做多数投票：

```powershell
python scripts/ensemble_predictions.py `
    --pred_files `
        "outputs/test1_lr1e-5_post.txt" `
        "outputs/test1_lr2e-5_post.txt" `
        "outputs/test1_lr3e-5_post.txt" `
    --output_file "outputs/test1_ensemble.txt"
```

推荐先跑 `1e-5、2e-5、3e-5` 三个学习率。多数投票通常能减少多抽的错误，比只盯着单模型继续加 epoch 更稳。

## 前置准备

```bash
# 激活环境
conda activate nlp_project
```

---

## 脚本1：训练脚本（train_lora_improved.py）

### 功能
使用LoRA微调训练你的模型

### 完整训练命令

```bash
python scripts/train_lora_improved.py \
    --model_name_or_path "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen1.5-1.8B-Chat" \
    --data_path "数据集/train_augmented_instruction.json" \
    --output_dir "outputs/lora_model" \
    --lora_r 16 \
    --num_train_epochs 5 \
    --batch_size 2 \
    --learning_rate 1e-4 \
    --max_length 1024
```

### 参数说明

| 参数 | 值 | 说明 |
|------|-----|------|
| `--model_name_or_path` | 模型路径 | 基准模型位置 |
| `--data_path` | 训练集路径 | 你的训练数据 |
| `--output_dir` | 输出目录 | 保存训练后的模型 |
| `--lora_r` | 16 | LoRA秩（越大容量越大，显存要求越高） |
| `--num_train_epochs` | 5 | 训练轮数 |
| `--batch_size` | 2 | 批大小（显存不足改为1） |
| `--learning_rate` | 1e-4 | 学习率 |
| `--max_length` | 1024 | 最大序列长度 |

### 显存不足时

```bash
# 降低参数
python scripts/train_lora_improved.py \
    --model_name_or_path "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen1.5-1.8B-Chat" \
    --data_path "数据集/train_augmented_instruction.json" \
    --output_dir "outputs/lora_model" \
    --lora_r 8 \
    --num_train_epochs 5 \
    --batch_size 1 \
    --learning_rate 1e-4 \
    --max_length 512
```

---

## 脚本2：推理脚本（predict_ie_improved.py）

### 功能
使用训练好的模型对测试集进行推理

### 完整推理命令

```bash
python scripts/predict_ie_improved.py \
    --base_model "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen1.5-1.8B-Chat" \
    --lora_path "outputs/lora_model" \
    --test_file "数据集/test1.json" \
    --output_file "outputs/predictions.txt" \
    --batch_size 4
```

### 参数说明

| 参数 | 值 | 说明 |
|------|-----|------|
| `--base_model` | 模型路径 | 基准模型 |
| `--lora_path` | LoRA权重路径 | 训练后的模型位置 |
| `--test_file` | 测试集路径 | 要推理的数据 |
| `--output_file` | 输出文件路径 | 保存推理结果 |
| `--batch_size` | 4 | 批大小（可以调大以加快推理） |
| `--temperature` | 0.3 | 生成温度（越低越确定） |
| `--top_p` | 0.9 | Top-p采样参数 |

---

## 完整工作流

### 步骤1：训练模型（1-2小时）

```bash
conda activate nlp_project

python scripts/train_lora_improved.py \
    --model_name_or_path "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen1.5-1.8B-Chat" \
    --data_path "数据集/train_augmented_instruction.json" \
    --output_dir "outputs/lora_model" \
    --lora_r 16 \
    --num_train_epochs 5 \
    --batch_size 2 \
    --learning_rate 1e-4
```

### 步骤2：推理生成结果（10分钟）

```bash
python scripts/predict_ie_improved.py \
    --base_model "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen1.5-1.8B-Chat" \
    --lora_path "outputs/lora_model" \
    --test_file "数据集/test1.json" \
    --output_file "outputs/predictions.txt"
```

### 步骤3：查看结果

```bash
# Windows
type outputs\predictions.txt

# Linux/Mac
cat outputs/predictions.txt
```

---

## 常用命令快速参考

### 快速测试（显存紧张）
```bash
python scripts/train_lora_improved.py \
    --model_name_or_path "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen1.5-1.8B-Chat" \
    --data_path "数据集/train_augmented_instruction.json" \
    --output_dir "outputs/lora_model" \
    --lora_r 8 \
    --num_train_epochs 1 \
    --batch_size 1 \
    --learning_rate 1e-4 \
    --max_length 512
```

### 高质量训练（显存充足）
```bash
python scripts/train_lora_improved.py \
    --model_name_or_path "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen1.5-1.8B-Chat" \
    --data_path "数据集/train_augmented_instruction.json" \
    --output_dir "outputs/lora_model" \
    --lora_r 32 \
    --num_train_epochs 8 \
    --batch_size 2 \
    --learning_rate 5e-5 \
    --max_length 2048
```

### 快速推理（增加批大小）
```bash
python scripts/predict_ie_improved.py \
    --base_model "C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen1.5-1.8B-Chat" \
    --lora_path "outputs/lora_model" \
    --test_file "数据集/test1.json" \
    --output_file "outputs/predictions.txt" \
    --batch_size 8 \
    --temperature 0.2
```

---

## 监控训练进度

### 查看损失曲线
```bash
# 查看训练日志
tail outputs/lora_model/training_log.txt

# 或用TensorBoard
tensorboard --logdir outputs/lora_model
```

### 查看GPU使用
```bash
# 在另一个终端运行
nvidia-smi
```

---

## 脚本的改进

相比原始的 `train_lora.py`，改进脚本 `train_lora_improved.py` 的优化：

✅ **更好的学习率配置**
- 学习率：2e-4 → 1e-4（更稳定）
- 添加预热阶段（warmup_ratio=0.1）
- Cosine学习率调度

✅ **更大的容量**
- LoRA秩：8 → 16（参数更多）
- 序列长度：512 → 1024（上下文更多）

✅ **防止过拟合**
- 添加10%验证集
- 早停机制（3轮无改进停止）
- 自动选择最优检查点

✅ **格式修复**
- 推理脚本自动修复输出格式错误
- 自动纠正类别标签

---

## 预期准确率提升

- **原始**：20%
- **改进后**：45-55%（精确匹配）
- **提升**：+25-35%

---

## 快速问题排查

### 问题：显存不足
```bash
# 降低参数
--batch_size 1
--lora_r 8
--max_length 512
```

### 问题：训练太慢
```bash
# 增加梯度累积和批大小
--batch_size 4
--gradient_accumulation_steps 4
```

### 问题：推理结果格式错误
```bash
# 自动修复已启用，查看outputs目录
# 如果还有问题，可以手动检查：
type outputs/predictions.txt
```

### 问题：模型找不到
```bash
# 确保LoRA模型路径正确
# outputs/lora_model/ 应该包含以下文件：
# - adapter_config.json
# - adapter_model.safetensors
```

---

## 文件结构

```
自然语言处理/
├── scripts/
│   ├── train_lora_improved.py        ← 训练脚本
│   └── predict_ie_improved.py        ← 推理脚本
│
├── 数据集/
│   ├── train_augmented_instruction.json  ← 你的训练集
│   └── test1.json                       ← 测试集
│
└── outputs/
    ├── lora_model/                  ← 训练后的模型
    └── predictions.txt              ← 推理结果
```

---

## 关键参数调整建议

### 如果准确率太低
```bash
# 增加训练轮数
--num_train_epochs 8

# 降低学习率
--learning_rate 5e-5

# 增加LoRA秩
--lora_r 32

# 增加序列长度
--max_length 2048
```

### 如果训练太慢
```bash
# 减少序列长度
--max_length 512

# 增加批大小（显存允许）
--batch_size 4

# 减少训练轮数（临时测试）
--num_train_epochs 2
```

### 如果显存不足
```bash
# 最小化配置
--batch_size 1
--lora_r 8
--max_length 512
--gradient_accumulation_steps 16
```

---

## 技术细节

### train_lora_improved.py 的改进
1. **验证集和早停**：10%数据作为验证集，3轮无改进自动停止
2. **学习率调度**：使用Cosine调度替代线性衰减
3. **梯度检查点**：启用以节省显存
4. **显存清理**：每步自动清理显存缓存

### predict_ie_improved.py 的改进
1. **批量推理**：支持批处理以加快推理速度
2. **自动后处理**：修复格式错误和纠正标签
3. **进度显示**：使用进度条显示推理进度
4. **多温度支持**：可调节生成的确定性

---

**预期准确率提升：20% → 45-55%**

开始训练：
```bash
conda activate nlp_project
python scripts/train_lora_improved.py ...
```
