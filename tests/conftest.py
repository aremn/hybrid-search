import os
import re
import zlib
from collections.abc import Iterator

import numpy as np
import psycopg
import pytest

from hybrid_search.store import Document, Store

EVERYONE = frozenset({"everyone"})


class TopicEmbedder:
    """Puts words of one topic on one axis, so synonyms are close and results are predictable."""

    TOPICS = [{"car", "automobile", "vehicle"}, {"doctor", "physician"}, {"rain", "storm"}]

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def documents(self, texts):
        self.embedded += texts
        return [self.query(text) for text in texts]

    def query(self, text):
        words = re.findall(r"\w+", text.lower())
        # A little noise, because equal vectors are a special case for the index.
        noise = np.random.default_rng(zlib.crc32(text.encode()))
        vector = noise.normal(scale=0.01, size=384).astype(np.float32)
        for axis, topic in enumerate(self.TOPICS):
            vector[axis] += sum(word in topic for word in words)
        return vector / np.linalg.norm(vector)


def document(id: str, text: str, groups=EVERYONE, title: str = "") -> Document:
    return Document(id, title, text, frozenset(groups))


@pytest.fixture
def embedder() -> TopicEmbedder:
    return TopicEmbedder()


@pytest.fixture
def store(embedder: TopicEmbedder) -> Iterator[Store]:
    url = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(url, autocommit=True) as db:
        db.execute("DROP TABLE IF EXISTS postings, chunks, documents")
    store = Store(url, embedder)
    yield store
    store.close()
