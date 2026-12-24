from collections import defaultdict
from collections.abc import Collection, Sequence
from enum import StrEnum

from hybrid_search.models import Reranker
from hybrid_search.store import Chunk, Store

CANDIDATES = 50
RERANKED = 30


class Mode(StrEnum):
    WORDS = "words"
    MEANING = "meaning"
    HYBRID = "hybrid"
    RERANKED = "reranked"


def search(
    store: Store,
    query: str,
    groups: Collection[str],
    *,
    limit: int = 10,
    mode: Mode = Mode.HYBRID,
    reranker: Reranker | None = None,
) -> list[Chunk]:
    """Return the best chunk of each document, best document first."""
    match mode:
        case Mode.WORDS:
            chunks = store.by_words(query, groups, CANDIDATES)
        case Mode.MEANING:
            chunks = store.by_meaning(query, groups, CANDIDATES)
        case Mode.HYBRID | Mode.RERANKED:
            chunks = fuse(
                store.by_words(query, groups, CANDIDATES),
                store.by_meaning(query, groups, CANDIDATES),
            )
    if mode == Mode.RERANKED:
        if reranker is None:
            raise ValueError("This mode needs a reranker")
        chunks = chunks[:RERANKED]
        scores = reranker.scores(query, [chunk.text for chunk in chunks]) if chunks else []
        ranked = sorted(zip(scores, chunks, strict=True), key=lambda pair: -pair[0])
        chunks = [chunk for _, chunk in ranked]

    best: dict[str, Chunk] = {}
    for chunk in chunks:
        best.setdefault(chunk.document_id, chunk)
    return list(best.values())[:limit]


def fuse(*rankings: Sequence[Chunk]) -> list[Chunk]:
    """Reciprocal rank fusion. BM25 and cosine scores have no common scale, ranks do."""
    scores: defaultdict[Chunk, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk] += 1 / (60 + rank)
    return sorted(scores, key=lambda chunk: (-scores[chunk], chunk.id))
