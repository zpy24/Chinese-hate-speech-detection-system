"""轻量 Mini-RAG：使用 TF-IDF + 最近邻检索为输入检索 1-2 个支持示例。

接口：
    rag = MiniRAG()
    rag.fit(list_of_texts)
    ctxs = rag.retrieve(query, k=2)
返回值是检索到的原始文本列表。
"""
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import numpy as np


class MiniRAG:
    def __init__(self, n_neighbors: int = 2):
        self.n_neighbors = n_neighbors
        self.vectorizer = TfidfVectorizer(max_features=32768)
        self.nn = None
        self.corpus = []
        self.embs = None

    def fit(self, corpus: List[str]):
        self.corpus = corpus
        self.embs = self.vectorizer.fit_transform(corpus)
        self.nn = NearestNeighbors(n_neighbors=min(self.n_neighbors, len(corpus)), metric='cosine')
        self.nn.fit(self.embs)

    def retrieve(self, query: str, k: int = None) -> List[str]:
        if k is None:
            k = self.n_neighbors
        qv = self.vectorizer.transform([query])
        dists, idxs = self.nn.kneighbors(qv, n_neighbors=min(k, len(self.corpus)))
        idxs = idxs[0]
        return [self.corpus[i] for i in idxs]


if __name__ == '__main__':
    # small demo
    docs = ["这是一个关于种族的话题。", "这是一个普通句子。", "讨论地域歧视的例子。"]
    rag = MiniRAG(n_neighbors=2)
    rag.fit(docs)
    print(rag.retrieve("地域 歧视 示例", k=2))
