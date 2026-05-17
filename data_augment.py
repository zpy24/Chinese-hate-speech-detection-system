import json
import random

def augment_data(input_file, output_file, augment_ratio=0.2):
    # 谐音替换字典 (示例)
    replacements = {
        '女拳': ['nvquan', '女拳', 'nv quan'],
        '小土豆': ['xiaotudou', '小土豆'],
        '黑人': ['heiren', '黑人', 'nigga'],
        # 添加更多
    }
    
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    augmented_data = data.copy()
    
    # 随机选择 20% 数据增强
    num_augment = int(len(data) * augment_ratio)
    selected = random.sample(data, num_augment)
    
    for item in selected:
        new_item = item.copy()
        text = new_item['input']
        for key, vals in replacements.items():
            if key in text:
                new_val = random.choice(vals)
                text = text.replace(key, new_val)
        new_item['input'] = text
        augmented_data.append(new_item)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(augmented_data, f, ensure_ascii=False, indent=2)
    
    print(f"数据增强完成，从 {len(data)} 到 {len(augmented_data)} 样本")

if __name__ == '__main__':
    augment_data('数据集/train_alpaca_updated.json', '数据集/train_augmented.json')