import re

import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None


def embedder():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # heavy import, only when needed
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def rrf_fuse(rankings: list[list[str]], k: int, rrf_k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0) + 1 / (rrf_k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)[:k]


class PassageIndex:
    def __init__(self, ids: list[str], texts: list[str], graph: nx.DiGraph | None = None):
        self.ids, self.texts, self.graph = ids, texts, graph
        self.vectors = embedder().encode(texts, normalize_embeddings=True, batch_size=64)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    @classmethod
    def from_graph(cls, g: nx.DiGraph) -> "PassageIndex":
        items = [(n, a["text"]) for n, a in g.nodes(data=True) if a["type"] == "passage"]
        return cls([n for n, _ in items], [t for _, t in items], graph=g)

    def _query_vector(self, query: str) -> np.ndarray:
        return embedder().encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]

    def _top(self, scores: np.ndarray, k: int) -> list[str]:
        return [self.ids[i] for i in np.argsort(-scores)[:k]]

    def keyword(self, query: str, k: int) -> list[str]:
        return self._top(self.bm25.get_scores(tokenize(query)), k)

    def dense(self, query: str, k: int) -> list[str]:
        return self._top(self.vectors @ self._query_vector(query), k)

    def hybrid(self, query: str, k: int) -> list[str]:
        n = len(self.ids)
        return rrf_fuse([self.dense(query, n), self.keyword(query, n)], k)

    def products_for(self, query: str, n: int = 3) -> list[str]:
        products = [(node, a["name"]) for node, a in self.graph.nodes(data=True) if a["type"] == "product"]
        if not products:
            return []
        vecs = embedder().encode([name for _, name in products], normalize_embeddings=True)
        order = np.argsort(-(vecs @ self._query_vector(query)))[:n]
        return [products[i][0] for i in order]

    def graph_hybrid(self, query: str, k: int) -> list[str]:
        n = len(self.ids)
        dense = self.dense(query, n)
        dense_rank = {pid: i for i, pid in enumerate(dense)}
        linked: list[str] = []
        for product in self.products_for(query):
            passages = [m for m in self.graph.successors(product)
                        if self.graph.edges[product, m]["rel"] == "mentioned_in" and m not in linked]
            linked += sorted(passages, key=dense_rank.get)
        return rrf_fuse([dense, self.keyword(query, n), linked], k)