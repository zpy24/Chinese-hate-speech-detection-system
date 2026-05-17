# 自然语言处理课程大作业：训练流水线说明

包含：
- `scripts/prepare_data.py`：把 `数据集/` 下的 JSON/TXT 转为 `jsonl`（SFT 形式）。
- `scripts/losses.py`：实现了轻量的 `format_loss` 与 `span_loss` 函数。
- `scripts/mini_rag.py`：TF-IDF + NearestNeighbors 的轻量检索实现（用于 Mini-RAG）。
- `scripts/train_sft.py`：训练脚本，支持基线 SFT；可通过命令行开关启用 `--format_loss`、`--span_loss`、`--mini_rag`、`--use_lora`。
- `scripts/run_demo.py`：快速 demo，演示预处理与 mini-RAG 检索。

快速开始（在 Windows cmd 中运行）：

1. 创建虚拟环境并安装依赖：

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. 预处理数据（示例）：

```
python scripts\prepare_data.py --input_dir 数据集 --output_file data\sft_train.jsonl --sample 200
```

3. 运行 demo 检索：

```
python scripts\run_demo.py
```

4. 启动训练（示例，需准备好模型权重）：

```
python scripts\train_sft.py --model_name_or_path <模型或本地路径> --train_file data\sft_train.jsonl --output_dir outputs\run1 --epochs 2 --batch_size 4 --format_loss --mini_rag --use_lora
```

说明：
- 训练脚本使用 `transformers` 的 `Trainer`，并提供在 `compute_loss` 中合并额外监督项的接口。
- LoRA 依赖 `peft`，请在需要时安装并确保模型结构支持目标模块名称（有些大模型需要调整 `target_modules`）。

如果你希望我直接运行一次 demo（在本机执行预处理并打印检索结果），或把训练脚本改为支持更具体的格式损失/边界标注，请告诉我你希望启用的具体配置（例如想用哪几个 format token、span 标签如何标注）。
