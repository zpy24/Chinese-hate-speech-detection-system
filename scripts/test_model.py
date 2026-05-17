from transformers import AutoModelForCausalLM, AutoTokenizer

# 替换为你本地模型的路径
model_path = "C:\\Users\\14222\\.cache\\modelscope\\hub\\models\\Qwen\\Qwen3-4B"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype="auto"
)

print("✅ 模型加载成功！")
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_properties(0))


messages = [{"role": "user", "content": "你好"}]
text = tokenizer.apply_chat_template(messages, tokenize=False)
print("Chat template output:\n", text)