import sys
from pathlib import Path
from unittest.mock import Mock, patch

import psycopg
import pytest

from hybrid_search import cli
from hybrid_search.search import Mode
from hybrid_search.store import Chunk, Store


@pytest.fixture
def run_cli(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "test")
    monkeypatch.setattr(cli, "LocalEmbedder", Mock(side_effect=AssertionError("loaded model")))
    monkeypatch.setattr(psycopg, "connect", Mock(side_effect=AssertionError("opened database")))

    def run(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", ["hybrid-search", *args, "--group", "staff"])
        cli.main()

    return run


@pytest.mark.parametrize("url", [None, "", "   "])
def test_missing_database_url(run_cli, monkeypatch, url):
    if url is None:
        monkeypatch.delenv("DATABASE_URL")
    else:
        monkeypatch.setenv("DATABASE_URL", url)
    with pytest.raises(SystemExit, match="DATABASE_URL"):
        run_cli("index", "examples")


def test_invalid_index_inputs(run_cli, tmp_path: Path):
    file = tmp_path / "doc.md"
    with pytest.raises(SystemExit, match="not changed"):
        run_cli("index", str(file))
    with pytest.raises(SystemExit, match="No .md or .txt"):
        run_cli("index", str(tmp_path))
    file.write_bytes(b"\xff")
    with pytest.raises(SystemExit, match="not changed"):
        run_cli("index", str(file))
    with pytest.raises(SystemExit, match="utf-8"):
        run_cli("index", str(tmp_path))
    file.write_text("hello")
    with pytest.raises(SystemExit, match="slash"):
        run_cli("index", str(tmp_path), "--source", "a/b")


@pytest.mark.parametrize(
    "args",
    [
        ("index", "examples"),
        ("search", "leave"),
        ("serve",),
        ("search", "leave", "--mode", "reranked"),
        ("serve", "--mode", "reranked"),
    ],
)
def test_connection_failure_skips_models(run_cli, args):
    psycopg.connect.side_effect = psycopg.OperationalError
    with (
        patch.object(cli, "LocalEmbedder") as model,
        patch.object(cli, "LocalReranker") as reranker,
    ):
        with pytest.raises(psycopg.OperationalError):
            run_cli(*args)
        model.assert_not_called()
        reranker.assert_not_called()


@pytest.mark.parametrize("source", ["", "   "])
def test_empty_explicit_source_cannot_replace_the_default_index(run_cli, source):
    with pytest.raises(SystemExit, match="source"):
        run_cli("index", "examples", "--source", source)


@pytest.mark.parametrize(
    ("args", "source"), [((), "examples"), (("--source", "handbook"), "handbook")]
)
def test_index_examples(run_cli, args, source):
    with patch.object(cli, "LocalEmbedder") as model, patch.object(cli, "Store") as store:
        store.return_value.sync.return_value = (3, 0)
        run_cli("index", "examples", *args)
        model.assert_called_once_with()
        store.assert_called_once_with("test", None)
        assert store.return_value.embedder is model.return_value
        actual_source, documents = store.return_value.sync.call_args.args
        assert actual_source == source
        assert [doc.id for doc in documents] == ["expenses.md", "laptops.md", "vacation.md"]
        assert all(doc.groups == {"staff"} for doc in documents)


def test_reranked_server_loads_both_models(run_cli):
    with (
        patch.object(cli, "Store") as store,
        patch.object(cli, "LocalEmbedder") as model,
        patch.object(cli, "LocalReranker") as reranker,
        patch.object(cli, "create_server") as server,
    ):
        run_cli("serve", "--mode", "reranked")
        model.assert_called_once_with()
        assert store.return_value.embedder is model.return_value
        reranker.assert_called_once_with()
        server.assert_called_once_with(
            store.return_value, ["staff"], Mode.RERANKED, reranker.return_value
        )
        store.return_value.close.assert_called_once_with()


def test_words_search_without_model(run_cli):
    with patch.object(cli, "Store") as store:
        store.return_value.by_words.return_value = []
        run_cli("search", "leave", "--mode", "words")
        store.assert_called_once_with("test", None)
        store.return_value.by_words.assert_called_once()


def test_search_shows_the_answer_late_in_the_passage(run_cli, capfd):
    answer = "Error code LP-07 at startup means the battery must be replaced."
    passage = "Laptop maintenance instructions. " * 10 + answer
    with patch.object(cli, "Store") as store:
        store.return_value.by_words.return_value = [Chunk(1, "examples/laptops.md", passage)]
        run_cli("search", "LP-07", "--mode", "words")
    assert answer in capfd.readouterr().out


def test_words_server_without_model(run_cli):
    with patch.object(cli, "Store") as store, patch.object(cli, "create_server") as server:
        run_cli("serve", "--mode", "words")
        store.assert_called_once_with("test", None)
        server.assert_called_once_with(store.return_value, ["staff"], Mode.WORDS, None)
        server.return_value.run.assert_called_once()


def test_store_requires_embedder_for_vectors():
    with patch("hybrid_search.store.psycopg.connect"), patch("hybrid_search.store.register_vector"):
        store = Store("test", None)
    with pytest.raises(ValueError, match="embedder"):
        store.put([])
    with pytest.raises(ValueError, match="embedder"):
        store.by_meaning("leave", ["staff"], 10)
