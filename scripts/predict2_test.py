"""使用 LoRA 模型对测试集进行预测并生成提交文件。

用法：
    python scripts/predict_test.py --base_model "C:\\Users\\14222\\.cache\\modelscope\\hub\\models\\Qwen\\Qwen3-4B" --lora_path "C:\\Users\\14222\\OneDrive\\Desktop\\自然语言处理\\checkpoint-500" --test_file "数据集/test1.json" --output_file "outputs/test1_pred.txt"
"""
import argparse
import json
import os
import torch
import faiss
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def parse_args():
    parser = argparse.ArgumentParser()
    # parser.add_argument("--base_model", default=r"C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen1.5-1.8B-Chat", help="基座模型路径")
    parser.add_argument("--base_model", default=r"C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen3-4B", help="基座模型路径")
    # parser.add_argument("--lora_path", default=r"E:\LLaMA-Factory\saves\Qwen1.5-1.8B-Chat\lora\train_2025-12-30-12-10-48\checkpoint-1350", help="LoRA 权重路径")
    parser.add_argument("--lora_path", default=r"C:\Users\14222\OneDrive\Desktop\自然语言处理\outputs\lora_qwen3_4b", help="LoRA 权重路径")
    # parser.add_argument("--base_model", default=r"C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen2.5-0.5B-Instruct", help="基座模型路径")
    # parser.add_argument("--lora_path", default=r"E:\LLaMA-Factory\saves\Qwen2.5-0.5B-Instruct\lora\train_2026-01-06-18-24-55\checkpoint-810", help="LoRA 权重路径")
    parser.add_argument("--test_file", default=r"./数据集/test1.json", help="测试集 JSON 文件路径")
    parser.add_argument("--output_file", default=r"./outputs/NLP-20231301071-14.txt", help="输出 TXT 文件路径")
    parser.add_argument("--ref_file1", default=r"./outputs/NLP-20231301071-7(0.3165).txt", help="参考预测结果文件1（Qwen3-4B）")
    parser.add_argument("--ref_file2", default=r"./outputs/NLP-20231301071-13(0.3152).txt", help="参考预测结果文件2（Qwen2.5-7B）")
    parser.add_argument("--use_reference", action="store_true", help="是否使用参考结果进行预测")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. 加载模型
    print(f"Loading base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16
    )
    
    print(f"Loading LoRA adapter: {args.lora_path}")
    model = PeftModel.from_pretrained(model, args.lora_path)
    model.eval()

    # 2. 准备 Prompt 模板 (基于 Paper 2 的详细指令)
    system_prompt = """你是一名混迹于中文互联网多年的网警，熟知梗文、网络用语，对各种网络言论有着敏锐的嗅觉。最近，你接到了上级的任务，需要对来自于贴吧、知乎、微博等社交媒体平台上的评论帖子进行检测，识别其中的仇恨言论，以维护网络环境的和谐。

可惜你发现网络上涌现出很多你难以理解的新词汇，上级贴心地准备了数据集供你学习。这份数据集中每条样本包含了评论或帖子的内容，以及所对应的四元组——"评论对象 | 论点 | 目标群体 | 是否构成仇恨言论"

具体的：
1. 评论对象（Target）：帖子的评述对象，如一个人或一个群体。当实例无具体目标时设为 NULL，例如:"保持安全!"。
2. 论点（Argument）：包含对评论目标关键论点的信息片段。这个信息片段可以是对评论对象的描述、评价、攻击等，也可以是评论对象的某种特征或行为。
3. 目标群体（Targeted Group）：指包含仇恨信息的评论对象-论点对涉及的目标群体。标注的目标群体包括 地域歧视、种族歧视、性别歧视、LGBTQ 歧视、其他 共 5 类。分别标记为 "Region""Racism""Sexism""LGBTQ""others" 。（如果不是仇恨内容则为 non-hate）
4. 是否仇恨（Hateful）：评论对象-论点对是否构成了对某些群体的仇恨言论。

对于非仇恨文本以及不包含特定群体的一般攻击性言论，同样需要对目标群体和观点进行抽取，并设为 non-hate。由于样本中可能有多个评论对象，因此可以包含多个四元组。

请严格按照顺序和格式提交，不要省略空格，以免影响成绩。每个四元组用 | 分隔，多个四元组用 [SEP] 分隔，末尾加 [END]。只输出结果，不要任何解释。"""

    # 3. 加载检索库 (SRAG)
    print("Loading retrieval index...")
    with open('retrieval_index.faiss', 'rb') as f:
        buffer = np.frombuffer(f.read(), dtype=np.uint8)
    index = faiss.deserialize_index(buffer)
    embeddings = np.load('embeddings.npy')
    with open('数据集/train_alpaca_updated.json', 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open('cots.json', 'r', encoding='utf-8') as f:
        cots = json.load(f)
    embed_tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    embed_model = AutoModel.from_pretrained('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

    # 4. 加载参考预测结果
    ref_results = [[], []]
    if args.use_reference:
        print(f"Loading reference results from {args.ref_file1} and {args.ref_file2}")
        try:
            with open(args.ref_file1, 'r', encoding='utf-8') as f:
                ref_results[0] = [line.strip() for line in f.readlines()]
            with open(args.ref_file2, 'r', encoding='utf-8') as f:
                ref_results[1] = [line.strip() for line in f.readlines()]
            print(f"Loaded {len(ref_results[0])} reference results from file 1")
            print(f"Loaded {len(ref_results[1])} reference results from file 2")
        except Exception as e:
            print(f"Warning: Failed to load reference results: {e}")
            args.use_reference = False

    # 5. 加载测试集
    with open(args.test_file, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    # 6. 批量推理
    results = []
    print("Starting inference...")

    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    with open(args.output_file, "w", encoding="utf-8") as out_f:
        for idx, item in enumerate(tqdm(test_data)):
            content = item.get("content") or item.get("text") or ""
            if not content:
                out_f.write("\n") # 空行占位
                continue
            
            # SRAG: 检索相似样本（暂时关闭以测试效果）
            # encoded_input = embed_tokenizer(content, padding=True, truncation=True, return_tensors='pt')
            # with torch.no_grad():
            #     model_output = embed_model(**encoded_input)
            # query_emb = mean_pooling(model_output, encoded_input['attention_mask'])
            # query_emb = torch.nn.functional.normalize(query_emb, p=2, dim=1).numpy()
            # distances, indices = index.search(query_emb, k=5)
            # few_shots = ""
            # for idx in indices[0]:
            #     if idx < len(train_data):
            #         sample_input = train_data[idx]['input']
            #         sample_output = train_data[idx]['output']
            #         cot = cots[idx]
            #         few_shots += f"输入：{sample_input}\n推理：{cot}\n输出：{sample_output}\n\n"
            
            # 构造 Chat 格式输入
            user_content = content
            
            # 如果使用参考结果，添加到用户提示中
            if args.use_reference and idx < len(ref_results[0]) and idx < len(ref_results[1]):
                ref1 = ref_results[0][idx].strip()
                ref2 = ref_results[1][idx].strip()
                if ref1 or ref2:
                    user_content = f"""内容：{content}

以下是其他模型的参考预测结果（仅供参考）：
模型A的预测：{ref1}
模型B的预测：{ref2}

请根据以上参考结果和你的分析，给出最终预测："""
            
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ]
            
            text_input = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            inputs = tokenizer([text_input], return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    temperature=0.3,    # 适度提高温度，避免过于确定性导致重复
                    top_p=0.85,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
            
            generated_ids = outputs[0][inputs.input_ids.shape[1]:]
            response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            
            # 写入文件，每行一个结果
            # 注意：如果 response 包含换行符，需要处理一下，保证每行对应一个样本
            response = response.replace("\n", " ") 
            out_f.write(response + "\n")
            out_f.flush() # 实时写入

    print(f"Done! Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
