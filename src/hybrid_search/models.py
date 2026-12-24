"""Small models that run on a CPU."""

from collections.abc import Iterable, Sequence
from typing import Protocol

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class Embedder(Protocol):
    def documents(self, texts: Sequence[str]) -> Iterable[np.ndarray]: ...

    def query(self, text: str) -> np.ndarray: ...


class Reranker(Protocol):
    def scores(self, query: str, texts: Sequence[str]) -> list[float]: ...


class LocalEmbedder:
    def __init__(self) -> None:
        self._model = TextEmbedding(EMBEDDING_MODEL)

    def documents(self, texts: Sequence[str]) -> Iterable[np.ndarray]:
        return self._model.passage_embed(texts, batch_size=32)

    def query(self, text: str) -> np.ndarray:
        return next(iter(self._model.query_embed(text)))


class LocalReranker:
    def __init__(self) -> None:
        self._model = TextCrossEncoder(RERANKER_MODEL)

    def scores(self, query: str, texts: Sequence[str]) -> list[float]:
        return list(self._model.rerank(query, texts, batch_size=16))
