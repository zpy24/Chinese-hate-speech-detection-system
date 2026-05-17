import json
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def generate_cot(train_file, cot_file, model_path=r"C:\Users\14222\.cache\modelscope\hub\models\Qwen\Qwen3-4B"):
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, device_map='auto')
    
    # 加载训练数据
    with open(train_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    cot_prompt = """你是一名混迹于中文互联网多年的网警，熟知梗文、网络用语，对各种网络言论有着敏锐的嗅觉。最近，你接到了上级的任务，需要对来自于贴吧、知乎、微博等社交媒体平台上的评论帖子进行检测，识别其中的仇恨言论，以维护网络环境的和谐。

可惜你发现网络上涌现出很多你难以理解的新词汇，上级贴心地准备了数据集供你学习。这份数据集中每条样本包含了评论或帖子的内容，以及所对应的四元组——"评论对象 | 论点 | 目标群体 | 是否构成仇恨言论"

具体的：
1. 评论对象（Target）：帖子的评述对象，如一个人或一个群体。当实例无具体目标时设为 NULL，例如:"保持安全!"。
2. 论点（Argument）：包含对评论目标关键论点的信息片段。这个信息片段可以是对评论对象的描述、评价、攻击等，也可以是评论对象的某种特征或行为。
3. 目标群体（Targeted Group）：指包含仇恨信息的评论对象-论点对涉及的目标群体。标注的目标群体包括 地域歧视、种族歧视、性别歧视、LGBTQ 歧视、其他 共 5 类。分别标记为 "Region""Racism""Sexism""LGBTQ""others" 。（如果不是仇恨内容则为 non-hate）
4. 是否仇恨（Hateful）：评论对象-论点对是否构成了对某些群体的仇恨言论。

对于非仇恨文本以及不包含特定群体的一般攻击性言论，同样需要对目标群体和观点进行抽取，并设为 non-hate。由于样本中可能有多个评论对象，因此可以包含多个四元组。

你的任务是根据下面一条样本内容撰写你的理解，逐步从评论正向推理出这个四元组。

【以下开始你的任务】
{sample}

请逐步推理："""

    cots = []
    total = len(data)
    for idx, item in enumerate(data, 1):
        sample = item['input']
        prompt = cot_prompt.format(sample=sample)
        
        inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        cot = tokenizer.decode(outputs[0], skip_special_tokens=True).split('请逐步推理：')[-1].strip()
        cots.append(cot)
        print(f"已完成 {idx}/{total} 条 ({(idx/total)*100:.2f}%)")
    
    # 保存 CoT
    with open(cot_file, 'w', encoding='utf-8') as f:
        json.dump(cots, f, ensure_ascii=False, indent=2)
    
    print(f"CoT 生成完成，保存到 {cot_file}")

if __name__ == '__main__':
    generate_cot('数据集/train_alpaca_updated.json', 'cots.json')