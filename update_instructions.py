import json

def update_instructions():
    # 读取新指令
    with open('improved_instruction.json', 'r', encoding='utf-8') as f:
        new_instr_data = json.load(f)
        new_instruction = new_instr_data["instruction"]
    
    # 读取训练数据
    with open('数据集/train_alpaca.json', 'r', encoding='utf-8') as f:
        data_list = json.load(f)
    
    # 更新每个条目的 instruction
    for item in data_list:
        item["instruction"] = new_instruction
    
    # 保存更新后的文件
    with open('数据集/train_alpaca_updated.json', 'w', encoding='utf-8') as f:
        json.dump(data_list, f, ensure_ascii=False, indent=2)
    
    print("指令更新完成，已保存到 数据集/train_alpaca_updated.json")

if __name__ == '__main__':
    update_instructions()