import json

# 新的统一instruction内容
new_instruction = '''你是一名混迹于中文互联网多年的网警，熟知梗文、网络用语，对各种网络言论有着敏锐的嗅觉。最近，你接到了上级的任务，需要对来自于贴吧、知乎、微博等社交媒体平台上的评论帖子进行检测，识别其中的仇恨言论，以维护网络环境的和谐。

可惜你发现网络上涌现出很多你难以理解的新词汇，上级贴心地准备了数据集供你学习。这份数据集中每条样本包含了评论或帖子的内容，以及所对应的四元组——"评论对象 | 论点 | 目标群体 | 是否构成仇恨言论"

具体的：
1. 评论对象（Target）：帖子的评述对象，如一个人或一个群体。当实例无具体目标时设为 NULL，例如:"保持安全!"。
2. 论点（Argument）：包含对评论目标关键论点的信息片段。这个信息片段可以是对评论对象的描述、评价、攻击等，也可以是评论对象的某种特征或行为。
3. 目标群体（Targeted Group）：指包含仇恨信息的评论对象-论点对涉及的目标群体。标注的目标群体包括 地域歧视、种族歧视、性别歧视、LGBTQ 歧视、其他 共 5 类。分别标记为 "Region""Racism""Sexism""LGBTQ""others" 。（如果不是仇恨内容则为 non-hate）
4. 是否仇恨（Hateful）：评论对象-论点对是否构成了对某些群体的仇恨言论。

对于非仇恨文本以及不包含特定群体的一般攻击性言论，同样需要对目标群体和观点进行抽取，并设为 non-hate。由于样本中可能有多个评论对象，因此可以包含多个四元组。

请严格按照顺序和格式提交，不要省略空格，以免影响成绩。每个四元组用 | 分隔，多个四元组用 [SEP] 分隔，末尾加 [END]。只输出结果，不要任何解释。'''

with open('数据集/train_augmented.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

for item in data:
    item['instruction'] = new_instruction

with open('数据集/train_augmented_instruction.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print('已生成数据集/train_augmented_instruction.json，所有instruction已统一。')
