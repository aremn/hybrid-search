"""Measure what a permission filter does to vector search. Run after run.py on its database.

    python evals/permissions.py --database-url postgresql://...

Takes a user who may see a small share of the chunks and compares the ten results of each index
setting with the ten nearest chunks the user may see, found without the index.
"""

import argparse

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

NEAREST = "SELECT id FROM filtered WHERE visible ORDER BY embedding <=> %s LIMIT 10"
QUESTIONS = 200


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url", required=True)
    db = psycopg.connect(parser.parse_args().database_url, autocommit=True)
    register_vector(db)
    print("| Visible chunks | Index setting | Results per question | Of the true ten |")
    print("| --- | --- | --- | --- |")
    for share in (0.1, 0.01):
        db.execute("SELECT setseed(0.5)")
        db.execute(
            "CREATE TEMP TABLE filtered AS"
            " SELECT id, embedding, random() < %s AS visible FROM chunks ORDER BY id",
            [share],
        )
        # Other chunks' vectors serve as questions, so nothing has to be embedded here.
        questions = [
            row[0]
            for row in db.execute(
                "SELECT embedding FROM filtered WHERE NOT visible ORDER BY id LIMIT %s", [QUESTIONS]
            )
        ]
        exact = [ids(db, question) for question in questions]
        db.execute("CREATE INDEX ON filtered USING hnsw (embedding vector_cosine_ops)")
        db.execute("SET enable_seqscan = off")
        db.execute("SET hnsw.ef_search = 100")
        for setting in ("off", "strict_order", "relaxed_order"):
            db.execute(f"SET hnsw.iterative_scan = {setting}")
            found = [ids(db, question) for question in questions]
            size = np.mean([len(result) for result in found])
            hits = np.mean([len(f & e) / len(e) for f, e in zip(found, exact, strict=True)])
            print(f"| {share:.0%} | `{setting}` | {size:.1f} | {hits:.1%} |")
        db.execute("DROP TABLE filtered")
        db.execute("RESET enable_seqscan")


def ids(db: psycopg.Connection, question: np.ndarray) -> set[int]:
    return {row[0] for row in db.execute(NEAREST, [question])}


if __name__ == "__main__":
    main()
