import json
import os

# ==============================
# 三级提示模板（可按需修改）
# ==============================
SYSTEM_PROMPT = """你是一名专业的中文仇恨言论检测专家，能够识别隐含的、间接的和文化特定的仇恨表达。你熟悉网络用语、谐音梗、黑话和历史事件的歧义用法。"""

TASK_PROMPT = """请分析以下社交媒体评论，提取所有仇恨四元组。每个四元组必须严格遵循格式：
Target | Argument | Targeted Group | Hateful
多个四元组用 [SEP] 分隔，末尾加 [END]。
- Target 和 Argument 必须是原文子串。
- Targeted Group 可选值：Region, Racism, Sexism, LGBTQ, others, non-hate
- Hateful 可选值：hate, non-hate
- 非仇恨内容也必须输出，Targeted Group 和 Hateful 填 non-hate。"""

EXAMPLE_PROMPT = """【示例1】
输入：同还是人人，黑是人兽
输出：同 | 人人 | non-hate | non-hate [SEP] 黑 | 人兽 | Racism | hate [END]

【示例2】
输入：南方的小土豆都该被开除
输出：南方的小土豆 | 都该被开除 | Region | hate [END]

【示例3】
输入：你可真是头蠢驴
输出：你 | 可真是头蠢驴 | non-hate | non-hate [END]"""

# 合并三级提示
INSTRUCTION = f"{SYSTEM_PROMPT}\n\n{TASK_PROMPT}\n\n{EXAMPLE_PROMPT}"

# ==============================
# 配置路径
# ==============================
INPUT_JSONL = "C:\\Users\\14222\\OneDrive\\Desktop\\自然语言处理\\数据集\\train.json"        # 你的原始 JSONL 文件路径
OUTPUT_JSON = "C:\\Users\\14222\\OneDrive\\Desktop\\自然语言处理\\数据集\\train_alpaca.json" # 输出的 Alpaca JSON 数组文件

# ==============================
# 转换逻辑
# ==============================
def convert():
    alpaca_data = []
    # 先尝试把整个文件当作 JSON 数组一次性加载（适用于 train.json 是数组的情况）
    with open(INPUT_JSONL, "r", encoding="utf-8") as f:
        text = f.read()
    text_strip = text.lstrip()
    try:
        if text_strip.startswith("["):
            data = json.loads(text)
            if isinstance(data, list):
                for record in data:
                    if not isinstance(record, dict):
                        continue
                    content = (record.get("content") or record.get("text") or "").strip()
                    output = (record.get("output") or "").strip()
                    if not content or not output:
                        continue
                    alpaca_data.append({"instruction": INSTRUCTION, "input": content, "output": output})
                # 写入并返回
                with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(alpaca_data, f, ensure_ascii=False, indent=2)
                print(f"✅ 转换完成！共处理 {len(alpaca_data)} 条样本。")
                print(f"输出文件: {os.path.abspath(OUTPUT_JSON)}")
                return
        # 否则 fallthrough 到按行或按对象解析
    except json.JSONDecodeError:
        # 如果一次性解析失败（文件可能包含数组风格但有多余的逗号或注释），我们退回到更宽容的按对象解析
        pass

    # 宽容解析：按行读取，合并以大括号匹配的 JSON 对象（可处理数组中换行/逗号样式）
    brace_depth = 0
    buf_lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # 跳过纯数组标记或逗号
        if line in ("[", "]", ","):
            continue
        # 如果行看起来像一个单独的结束符，也跳过
        if line == '},' or line == '},' or line == '},':
            # 这会在对象边界处出现，合并逻辑会处理
            pass

        # 更新 brace depth
        brace_depth += line.count("{")
        brace_depth -= line.count("}")
        buf_lines.append(raw_line)

        # 当 brace_depth 回到 0 时，我们认为收集到一个完整对象
        if brace_depth == 0 and buf_lines:
            obj_text = "\n".join(buf_lines).strip().rstrip(',')
            try:
                record = json.loads(obj_text)
                if isinstance(record, dict):
                    content = (record.get("content") or record.get("text") or "").strip()
                    output = (record.get("output") or "").strip()
                    if content and output:
                        alpaca_data.append({"instruction": INSTRUCTION, "input": content, "output": output})
            except json.JSONDecodeError as e:
                print(f"跳过无效片段: {obj_text[:80]}... 错误: {e}")
            buf_lines = []

    # 写入 Alpaca 格式的 JSON 数组
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(alpaca_data, f, ensure_ascii=False, indent=2)

    print(f"✅ 转换完成！共处理 {len(alpaca_data)} 条样本。")
    print(f"输出文件: {os.path.abspath(OUTPUT_JSON)}")

    # 写入 Alpaca 格式的 JSON 数组
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(alpaca_data, f, ensure_ascii=False, indent=2)

    print(f"✅ 转换完成！共处理 {len(alpaca_data)} 条样本。")
    print(f"输出文件: {os.path.abspath(OUTPUT_JSON)}")

if __name__ == "__main__":
    convert()