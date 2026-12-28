"""Documents, their chunks and two ways to rank them, all in PostgreSQL."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from importlib.resources import files

import psycopg
from pgvector.psycopg import register_vector

from hybrid_search.models import Embedder

CHUNK_WORDS = 300  # about 450 tokens, the embedding model reads 512
OVERLAP_WORDS = 50

BM25 = """
WITH query AS (
    SELECT unnest(tsvector_to_array(to_tsvector('english', %(query)s))) AS term
), corpus AS (
    SELECT count(*)::float8 AS chunks, avg(length)::float8 AS average_length FROM chunks
), rarity AS (
    SELECT term, ln(1 + (chunks - count(*) + 0.5) / (count(*) + 0.5)) AS weight
    FROM postings JOIN query USING (term) CROSS JOIN corpus
    GROUP BY term, chunks
)
SELECT chunks.id, chunks.document_id, chunks.text
FROM postings
JOIN rarity USING (term)
JOIN chunks ON chunks.id = postings.chunk_id
CROSS JOIN corpus
WHERE chunks.groups && %(groups)s
GROUP BY chunks.id
ORDER BY sum(
    weight * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * length / average_length))
) DESC, chunks.id
LIMIT %(limit)s
"""

NEAREST = """
WITH nearest AS MATERIALIZED (
    SELECT id, document_id, text, embedding <=> %(embedding)s AS distance
    FROM chunks
    WHERE groups && %(groups)s
    ORDER BY distance
    LIMIT %(limit)s
)
SELECT id, document_id, text FROM nearest ORDER BY distance, id
"""


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    groups: frozenset[str]


@dataclass(frozen=True)
class Chunk:
    id: int
    document_id: str
    text: str


def split(text: str) -> list[str]:
    words = text.split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    starts = range(0, max(len(words) - OVERLAP_WORDS, 1), step)
    return [" ".join(words[start : start + CHUNK_WORDS]) for start in starts]


def validate_source(source: str) -> None:
    if not source.strip():
        raise ValueError("A source name cannot be empty")
    if "/" in source:
        # Otherwise syncing "a" would delete the documents of "a/b".
        raise ValueError(f"A source name cannot contain a slash: {source}")


class Store:
    def __init__(self, url: str, embedder: Embedder | None) -> None:
        self._url = url
        self.embedder = embedder
        with psycopg.connect(url, autocommit=True) as db:
            db.execute(files("hybrid_search").joinpath("schema.sql").read_text("utf-8"))
        self._connect()

    def _connect(self) -> None:
        self._db = psycopg.connect(self._url, autocommit=True)
        register_vector(self._db)
        # After a few searches PostgreSQL would switch to one plan for all users. It cannot know
        # how much a user may see, guesses 1%, and a search goes from 20 ms to 8 seconds.
        self._db.execute("SET plan_cache_mode = force_custom_plan")

    def reconnect_if_lost(self) -> None:
        """For a server that outlives its connection. Do not call it inside a transaction."""
        try:
            self._db.execute("SELECT 1")
        except psycopg.OperationalError:
            self._db.close()
            self._connect()

    def close(self) -> None:
        self._db.close()

    def sync(self, source: str, documents: Sequence[Document]) -> tuple[int, int]:
        """Make the store hold exactly these documents of a source. Return embedded and deleted.

        A file that somebody deleted or withdrew must not stay in the answers.
        """
        validate_source(source)
        documents = [replace(document, id=f"{source}/{document.id}") for document in documents]
        with self._db.transaction():
            self._lock([source])
            embedded = self.put(documents)
            deleted = self._db.execute(
                "DELETE FROM documents WHERE starts_with(id, %s) AND id <> ALL(%s)",
                [f"{source}/", [document.id for document in documents]],
            ).rowcount
        return embedded, deleted

    def put(self, documents: Sequence[Document]) -> int:
        """Add or replace documents. Return how many had new text and were embedded."""
        if self.embedder is None:
            raise ValueError("Indexing needs an embedder")
        # The last version of an id wins. Sorted, so parallel calls lock in one order.
        latest = sorted({document.id: document for document in documents}.items())
        with self._db.transaction():
            self._lock(sorted({id.partition("/")[0] for id, _ in latest if "/" in id}))
            changed = [document for _, document in latest if self._replace(document)]
            parts = [(document, part) for document in changed for part in split(document.text)]
            # The title goes into every chunk, so a chunk from the middle keeps its subject.
            texts = [f"{document.title}\n{part}".strip() for document, part in parts]
            rows = [
                (document.id, text, sorted(document.groups), embedding)
                for (document, _), text, embedding in zip(
                    parts, texts, self.embedder.documents(texts), strict=True
                )
            ]
            with self._db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO chunks (document_id, text, groups, embedding)"
                    " VALUES (%s, %s, %s, %s)",
                    rows,
                )
            self._count_terms([document.id for document in changed])
        return len(changed)

    def _lock(self, sources: list[str]) -> None:
        """One writer per source at a time, until the transaction ends.

        Two syncs do not see each other's new documents, so neither would delete them. And a sync
        locks rows twice, to write and to delete, so a parallel put could end in a deadlock.
        """
        for source in sources:
            self._db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", [source])

    def _replace(self, document: Document) -> bool:
        """Lock the document. Return False if only its groups may have changed."""
        # The update changes nothing. It locks the row, so a parallel call cannot delete it.
        old = self._db.execute(
            """
            INSERT INTO documents VALUES (%s, '', '')
            ON CONFLICT (id) DO UPDATE SET title = documents.title
            RETURNING title, text
            """,
            [document.id],
        ).fetchone()
        if old == (document.title, document.text):
            self._db.execute(
                "UPDATE chunks SET groups = %s WHERE document_id = %s",
                [sorted(document.groups), document.id],
            )
            return False
        self._db.execute(
            "UPDATE documents SET title = %s, text = %s WHERE id = %s",
            [document.title, document.text, document.id],
        )
        self._db.execute("DELETE FROM chunks WHERE document_id = %s", [document.id])
        return True

    def _count_terms(self, document_ids: list[str]) -> None:
        self._db.execute(
            """
            INSERT INTO postings
            SELECT lexeme, id, cardinality(positions)
            FROM chunks CROSS JOIN unnest(to_tsvector('english', text))
            WHERE document_id = ANY(%s)
            """,
            [document_ids],
        )
        self._db.execute(
            """
            UPDATE chunks
            SET length = (SELECT coalesce(sum(count), 0) FROM postings WHERE chunk_id = chunks.id)
            WHERE document_id = ANY(%s)
            """,
            [document_ids],
        )

    def delete(self, document_id: str) -> None:
        self._db.execute("DELETE FROM documents WHERE id = %s", [document_id])

    def read(self, document_id: str, groups: Collection[str]) -> Document | None:
        """Return None both for a missing document and for one the caller may not see."""
        row = self._db.execute(
            """
            SELECT title, documents.text, groups
            FROM documents JOIN chunks ON document_id = documents.id
            WHERE documents.id = %s AND groups && %s
            LIMIT 1
            """,
            [document_id, list(groups)],
        ).fetchone()
        return row and Document(document_id, row[0], row[1], frozenset(row[2]))

    def by_words(self, query: str, groups: Collection[str], limit: int) -> list[Chunk]:
        rows = self._db.execute(BM25, {"query": query, "groups": list(groups), "limit": limit})
        return [Chunk(*row) for row in rows]

    def by_meaning(self, query: str, groups: Collection[str], limit: int) -> list[Chunk]:
        if self.embedder is None:
            raise ValueError("Vector search needs an embedder")
        embedding = self.embedder.query(query)
        with self._db.transaction():
            # The index knows nothing about groups. Without these settings it returns its nearest
            # chunks, the filter drops them, and a user with few documents finds nothing.
            # strict_order is not enough: it drops chunks that the scan meets out of order.
            self._db.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            self._db.execute("SET LOCAL hnsw.ef_search = 100")
            rows = self._db.execute(
                NEAREST, {"embedding": embedding, "groups": list(groups), "limit": limit}
            )
            return [Chunk(*row) for row in rows]
