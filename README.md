# hybrid-search

[![CI](https://github.com/aremn/hybrid-search/actions/workflows/ci.yml/badge.svg)](https://github.com/aremn/hybrid-search/actions/workflows/ci.yml)

Search over company documents where every user sees only their own. Keyword search, vector search
and permissions live in one PostgreSQL database, and an agent uses it through MCP.

Filtering by permissions quietly breaks vector search. For a user who may see 1% of the texts:

| | Results, of 10 | Of the true ten |
| --- | --- | --- |
| pgvector by default | 1.0 | 9.6% |
| **This project** | **10.0** | **99.8%** |

[How it was measured](#permissions-break-vector-search-quietly)

```mermaid
flowchart LR
    Q[Question] --> W[BM25 by words]
    Q --> V[pgvector by meaning]
    G[User's groups] --> W & V
    W & V --> F[Rank fusion]
    F --> R[Reranker, optional]
    R --> A[Best passage per document]
```

## Which search is better

Measured on two public sets from BEIR, with every test question. nDCG@10 is 1 when the best
documents come first. The difference is against vector search, with a 95% interval from a paired
bootstrap over questions.

**SciFact**, 5,183 abstracts, 300 scientific claims:

| Search | nDCG@10 | Against vectors | Recall@10 | Median time |
| --- | --- | --- | --- | --- |
| BM25 | 0.690 | -0.028 (-0.064, +0.007) | 0.826 | 21 ms |
| Vectors | 0.719 | | 0.844 | 11 ms |
| **Hybrid** | **0.732** | +0.013 (-0.013, +0.039) | 0.859 | 35 ms |
| Hybrid, reranked | 0.705 | -0.014 (-0.046, +0.017) | 0.831 | 1,242 ms |

**NFCorpus**, 3,633 medical articles, 323 questions from ordinary people:

| Search | nDCG@10 | Against vectors | Recall@10 | Median time |
| --- | --- | --- | --- | --- |
| BM25 | 0.323 | -0.016 (-0.036, +0.004) | 0.156 | 33 ms |
| Vectors | 0.340 | | 0.162 | 6 ms |
| **Hybrid** | **0.358** | +0.019 (+0.005, +0.033) | 0.171 | 44 ms |
| Hybrid, reranked | 0.357 | +0.017 (+0.000, +0.035) | 0.171 | 1,207 ms |

- Hybrid search is the default. Its gain is small: clear on NFCorpus, within the noise on SciFact.
- The reranker took about 30 times longer on a CPU and improved nothing over plain hybrid search. It was
  trained on web questions, so it may still help on other texts. It stays off until measured.

Scores for every question are in [evals/results](evals/results).

## Permissions break vector search quietly

A vector index returns its nearest chunks first and PostgreSQL applies the filter after that. If
most of them belong to other people, the user gets a short list or nothing, and no error. This is
how it looks on SciFact for 200 questions that each have ten visible chunks to find:

| User may see | `hnsw.iterative_scan` | Results, of 10 | Of the true ten |
| --- | --- | --- | --- |
| 10% of chunks | `off` (default) | 8.8 | 87.4% |
| 10% | `strict_order` | 10.0 | 99.2% |
| 10% | `relaxed_order` | 10.0 | 99.6% |
| 1% of chunks | `off` (default) | 1.0 | 9.6% |
| 1% | `strict_order` | 10.0 | 99.4% |
| 1% | `relaxed_order` | 10.0 | 99.8% |

The project uses `relaxed_order` and sorts the result again.

Groups are set by the operator when the server starts. They are not a tool argument, so a model
cannot ask for more. A document of another group looks the same as one that does not exist.

## Run it

```bash
docker compose up -d
export DATABASE_URL=postgresql://search:search@localhost:5432/search
uv sync
uv run hybrid-search index examples --group staff
uv run hybrid-search search "how many days off do I get" --group staff
uv run hybrid-search serve --group staff    # MCP at http://127.0.0.1:9100/mcp
```

`index` makes the index match the folder, so documents of deleted files disappear from the answers.
The folder's name tells sources apart. Give two folders with the same name different `--source` names,
or the second one replaces the first. An explicitly empty `--source` stops indexing so an unset
shell variable cannot accidentally replace the default source.

The models are small and run on a CPU: `bge-small-en-v1.5` for vectors and
`ms-marco-MiniLM-L-6-v2` as the reranker (`--mode reranked`). They download on first use.

To give the search to [agent-runs](https://github.com/aremn/agent-runs), start its worker with:

```bash
MCP_SERVERS='{"docs": {"url": "http://127.0.0.1:9100/mcp", "read_only": ["search_documents", "read_document"]}}'
```

## Details

- **BM25 in SQL.** PostgreSQL's `ts_rank` ignores how rare a word is. The [query](src/hybrid_search/store.py)
  computes BM25 from a table of term counts, with no extra extension.
- **Every search is planned for its user.** By default PostgreSQL reuses one plan after a few
  searches. It does not know how much a user may see, and here the eleventh search went from 20 ms
  to 8 seconds. The benchmark found this, not the tests, so now there is a test for it.
- **Fusion by rank.** BM25 and cosine scores have no common scale, so the two lists are merged by
  position (reciprocal rank fusion).
- **Replacing a document is atomic.** Text, vectors and term counts change in one transaction. If
  embedding fails, the old version stays searchable.
- **A folder is the source of truth.** `index` also removes documents whose files are gone. Ids start with
  the folder's name, so files with one name from two teams do not replace each other.
- **Unchanged text is not embedded again**, and new permissions apply at once.

## Tests

```bash
export TEST_DATABASE_URL=postgresql://search:search@localhost:5432/search
uv run pytest
```

Pytest creates a separate database on that server and drops it after the run. The Compose user
can create databases and install pgvector. The tests use real PostgreSQL and the MCP protocol,
with a predictable embedder instead of the model. CI also runs the commands above with the real models.

To repeat the measurements, create one empty database per dataset:

```bash
uv run python evals/run.py scifact --database-url $SCIFACT_URL --out evals/results/scifact.json
uv run python evals/permissions.py --database-url $SCIFACT_URL
```

## Limits

- English only: the word stemmer and both models are for English.
- BM25 reads the number and average length of all chunks on every query. That is fine for tens of
  thousands of chunks. Millions need these numbers stored.
- Word rarity is counted over all documents, so scores depend a little on texts the user cannot
  see. The texts themselves never leave the database.
- Each ranking looks at its 50 best chunks, and the reranker at 30. One long document can take many
  of these places, and then fewer documents are returned than asked for.
- One server process serves one set of groups.
- `index` stops at a folder without files and changes nothing, because the path may be wrong or a disk may be
  missing. So the last document of a folder cannot be removed this way.
- Groups are given per folder when it is indexed, not read from the files.
