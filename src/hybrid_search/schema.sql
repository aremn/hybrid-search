CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id text PRIMARY KEY,
    title text NOT NULL,
    text text NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id text NOT NULL REFERENCES documents ON DELETE CASCADE,
    text text NOT NULL,
    -- Who may see the document. It is here and not in documents, because
    -- both searches filter by it while they scan the chunks.
    groups text[] NOT NULL,
    length int NOT NULL DEFAULT 0,
    embedding vector(384) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
CREATE INDEX IF NOT EXISTS chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);

-- How often each term occurs in a chunk. PostgreSQL's own ts_rank does not know
-- how rare a term is, so BM25 is computed from this table.
CREATE TABLE IF NOT EXISTS postings (
    term text,
    chunk_id bigint REFERENCES chunks ON DELETE CASCADE,
    count int NOT NULL,
    PRIMARY KEY (term, chunk_id)
);
CREATE INDEX IF NOT EXISTS postings_chunk ON postings (chunk_id);
