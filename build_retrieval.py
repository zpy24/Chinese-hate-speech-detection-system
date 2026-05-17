import json
import faiss
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]  # First element of model_output contains all token embeddings
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def build_retrieval_index(train_file, index_file, embeddings_file):
    # 加载训练数据
    with open(train_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 提取输入文本
    texts = [item['input'] for item in data]
    
    # 加载嵌入模型 (使用 paraphrase-multilingual-MiniLM-L12-v2 via transformers)
    tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    model = AutoModel.from_pretrained('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
    
    # 生成嵌入
    embeddings = []
    for text in texts:
        encoded_input = tokenizer(text, padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            model_output = model(**encoded_input)
        sentence_embeddings = mean_pooling(model_output, encoded_input['attention_mask'])
        sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        embeddings.append(sentence_embeddings[0].numpy())
    
    embeddings = np.array(embeddings)
    
    # 构建 FAISS 索引
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # 内积索引
    index.add(embeddings)
    
    # 保存索引和嵌入
    faiss.write_index(index, index_file)
    np.save(embeddings_file, embeddings)
    
    print(f"索引构建完成，保存到 {index_file} 和 {embeddings_file}")

if __name__ == '__main__':
    build_retrieval_index('数据集/train_alpaca_updated.json', 'retrieval_index.faiss', 'embeddings.npy')