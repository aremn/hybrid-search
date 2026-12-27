"""Measure every search mode on a public BEIR dataset.

    python evals/run.py scifact --database-url postgresql://... --out evals/results/scifact.json

Prints nDCG@10 and recall@10 with the difference from vector search. The interval comes from a
paired bootstrap over questions: if it contains zero, the data cannot show a difference.
"""

import argparse
import csv
import io
import json
import math
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hybrid_search.models import EMBEDDING_MODEL, RERANKER_MODEL, LocalEmbedder, LocalReranker
from hybrid_search.search import Mode, search
from hybrid_search.store import Document, Store

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
GROUPS = frozenset({"public"})
TOP = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["scifact", "nfcorpus"])
    parser.add_argument("--database-url", required=True, help="an empty database for this dataset")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    documents, questions, relevant = load(args.dataset, args.data)
    store = Store(args.database_url, LocalEmbedder())
    started = time.perf_counter()
    for i in range(0, len(documents), 128):
        store.put(documents[i : i + 128])
    print(f"indexed {len(documents)} documents in {time.perf_counter() - started:.0f} s")

    reranker = LocalReranker()
    modes = {}
    for mode in Mode:
        scores, times = [], []
        for id, question in questions.items():
            started = time.perf_counter()
            found = search(store, question, GROUPS, limit=TOP, mode=mode, reranker=reranker)
            times.append(time.perf_counter() - started)
            ids = [chunk.document_id for chunk in found]
            scores.append((ndcg(ids, relevant[id]), recall(ids, relevant[id])))
        modes[mode.value] = {
            "ndcg": [round(ndcg, 4) for ndcg, _ in scores],
            "recall": [round(recall, 4) for _, recall in scores],
            "median_ms": round(1000 * float(np.median(times))),
        }
    result = {
        "dataset": args.dataset,
        "documents": len(documents),
        "questions": len(questions),
        "models": [EMBEDDING_MODEL, RERANKER_MODEL],
        "modes": modes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result) + "\n", encoding="utf-8")
    print(table(result))


type Dataset = tuple[list[Document], dict[str, str], dict[str, dict[str, int]]]


def load(dataset: str, folder: Path) -> Dataset:
    path = folder / f"{dataset}.zip"
    if path.exists():
        return read_dataset(dataset, path)

    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        download = Path(temp) / path.name
        urllib.request.urlretrieve(URL.format(dataset), download)
        data = read_dataset(dataset, download)
        download.replace(path)
        return data


def read_dataset(dataset: str, path: Path) -> Dataset:
    with zipfile.ZipFile(path) as archive:

        def read(name: str) -> io.TextIOWrapper:
            return io.TextIOWrapper(archive.open(f"{dataset}/{name}"), encoding="utf-8")

        documents = [
            Document(row["_id"], row["title"], row["text"], GROUPS)
            for row in map(json.loads, read("corpus.jsonl"))
        ]
        relevant: defaultdict[str, dict[str, int]] = defaultdict(dict)
        for row in csv.DictReader(read("qrels/test.tsv"), delimiter="\t"):
            if int(row["score"]) > 0:
                relevant[row["query-id"]][row["corpus-id"]] = int(row["score"])
        questions = {
            row["_id"]: row["text"]
            for row in map(json.loads, read("queries.jsonl"))
            if row["_id"] in relevant
        }
    return documents, questions, relevant


def ndcg(found: list[str], relevant: dict[str, int]) -> float:
    def gain(grades: list[int]) -> float:
        return sum(grade / math.log2(rank + 2) for rank, grade in enumerate(grades[:TOP]))

    return gain([relevant.get(id, 0) for id in found]) / gain(
        sorted(relevant.values(), reverse=True)
    )


def recall(found: list[str], relevant: dict[str, int]) -> float:
    return len(relevant.keys() & set(found)) / len(relevant)


def table(result: dict) -> str:
    base = np.array(result["modes"][Mode.MEANING]["ndcg"])
    picks = np.random.default_rng(0).integers(len(base), size=(10_000, len(base)))
    lines = [
        "| Search | nDCG@10 | Against vectors, 95% interval | Recall@10 | Median time |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, mode in result["modes"].items():
        difference = np.array(mode["ndcg"]) - base
        low, high = np.percentile(difference[picks].mean(axis=1), [2.5, 97.5])
        against = (
            "" if name == Mode.MEANING else f"{difference.mean():+.3f} ({low:+.3f}, {high:+.3f})"
        )
        lines.append(
            f"| {name} | {np.mean(mode['ndcg']):.3f} | {against} "
            f"| {np.mean(mode['recall']):.3f} | {mode['median_ms']} ms |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
