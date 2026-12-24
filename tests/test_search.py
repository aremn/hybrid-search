import os
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event

import pytest
from conftest import EVERYONE, TopicEmbedder, document

from hybrid_search.cli import text_files
from hybrid_search.search import Mode, fuse, search
from hybrid_search.store import Chunk, Store, split


def found(store, query, groups=EVERYONE, **kwargs):
    return [chunk.document_id for chunk in search(store, query, groups, **kwargs)]


def test_words_find_codes_and_meaning_finds_synonyms(store):
    store.put(
        [
            document("code", "Error E-4021 means the pump stopped"),
            document("car", "Every automobile needs an inspection"),
            document("rain", "The storm lasted a week"),
        ]
    )
    assert found(store, "E-4021", mode=Mode.WORDS) == ["code"]
    assert found(store, "vehicle", mode=Mode.WORDS) == []
    assert found(store, "vehicle", mode=Mode.MEANING)[0] == "car"
    assert found(store, "vehicle E-4021", mode=Mode.HYBRID)[:2] == ["code", "car"]


def test_a_rare_word_counts_more_than_a_common_one(store):
    store.put([document(f"common{i}", "pump pump pump report") for i in range(8)])
    store.put([document("rare", "gasket report")])
    assert found(store, "pump gasket", mode=Mode.WORDS)[0] == "rare"


@pytest.mark.parametrize("mode", [Mode.WORDS, Mode.MEANING, Mode.HYBRID])
def test_nobody_sees_documents_of_another_group(store, mode):
    store.put([document("open", "car price"), document("secret", "car price secret", {"board"})])
    assert found(store, "car secret", mode=mode) == ["open"]
    assert found(store, "car secret", {"board"}, mode=mode) == ["secret"]
    assert found(store, "car secret", set(), mode=mode) == []


def test_a_user_with_few_documents_still_finds_them(store):
    """The nearest 1500 chunks belong to others, more than the index returns at once."""
    store.put([document(f"other{i}", f"car {i}", {"others"}) for i in range(1500)])
    store.put([document(f"mine{i}", f"storm {i}", {"me"}) for i in range(5)])
    store._db.execute("SET enable_seqscan = off")  # small tables are scanned without the index
    assert len(found(store, "car", {"me"}, mode=Mode.MEANING)) == 5


def test_every_search_is_planned_for_its_user(store):
    """A shared plan appears only after about ten searches, so one search does not show it."""
    store.put([document("a", "car")])
    for _ in range(15):
        search(store, "car", EVERYONE)
    shared = store._db.execute(
        "SELECT generic_plans FROM pg_prepared_statements WHERE statement LIKE '%groups &&%'"
    ).fetchall()
    assert shared == [(0,), (0,)]


def test_reading_follows_the_same_permissions(store):
    store.put([document("secret", "text", {"board"}, title="Plan")])
    assert store.read("secret", {"board"}).title == "Plan"
    assert store.read("secret", EVERYONE) is None
    assert store.read("missing", EVERYONE) is None


def test_new_permissions_apply_without_embedding_again(store, embedder):
    store.put([document("a", "car")])
    embedder.embedded.clear()
    assert store.put([document("a", "car", {"board"})]) == 0
    assert embedder.embedded == []
    assert found(store, "car") == []
    assert found(store, "car", {"board"}) == ["a"]


def test_a_replaced_document_leaves_no_old_text(store):
    store.put([document("a", "car " * 900)])
    assert store.put([document("a", "storm")]) == 1
    assert found(store, "car", mode=Mode.WORDS) == []
    store.delete("a")
    assert found(store, "storm") == []


def test_the_last_version_in_one_batch_wins(store):
    store.put([document("a", "car"), document("a", "storm")])
    assert found(store, "car", mode=Mode.WORDS) == []
    assert found(store, "storm", mode=Mode.WORDS) == ["a"]


def test_a_failed_embedding_keeps_the_old_document(store, embedder, monkeypatch):
    store.put([document("a", "car")])
    monkeypatch.setattr(embedder, "documents", lambda texts: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        store.put([document("a", "storm")])
    assert found(store, "car", mode=Mode.WORDS) == ["a"]


def test_a_source_is_replaced_as_a_whole_and_others_stay(store):
    store.sync("hr", [document("readme", "car salary", {"hr"}), document("old", "car")])
    store.sync("hr-2", [document("old", "car")])
    assert store.sync("dev", [document("readme", "car build")]) == (1, 0)

    assert store.sync("hr", [document("readme", "car salary", {"hr"})]) == (0, 1)

    assert sorted(found(store, "car")) == ["dev/readme", "hr-2/old"]
    assert found(store, "car", {"hr"}) == ["hr/readme"]


def test_of_two_syncs_at_once_the_second_one_stays(store, embedder, monkeypatch):
    embedding, go_on = Event(), Event()
    embed = embedder.documents

    def slow(texts):
        embedding.set()
        go_on.wait(10)
        return embed(texts)

    monkeypatch.setattr(embedder, "documents", slow)
    other = Store(os.environ["TEST_DATABASE_URL"], TopicEmbedder())
    with ThreadPoolExecutor() as pool:
        first = pool.submit(store.sync, "hr", [document("withdrawn", "car")])
        assert embedding.wait(10)
        second = pool.submit(other.sync, "hr", [document("current", "car")])
        wait([second], timeout=0.5)
        go_on.set()
        assert (first.result(10), second.result(10)) == ((1, 0), (1, 1))
    other.close()
    assert found(store, "car") == ["hr/current"]


def test_a_sync_and_a_put_at_once_do_not_block_each_other(store, embedder, monkeypatch):
    store.sync("hr", [document("a", "car"), document("b", "car")])
    embedding, go_on = Event(), Event()
    embed = embedder.documents

    def slow(texts):
        embedding.set()
        go_on.wait(10)
        return embed(texts)

    monkeypatch.setattr(embedder, "documents", slow)
    other = Store(os.environ["TEST_DATABASE_URL"], TopicEmbedder())
    with ThreadPoolExecutor() as pool:
        first = pool.submit(store.sync, "hr", [document("b", "storm")])
        assert embedding.wait(10)
        second = pool.submit(other.put, [document("hr/a", "rain"), document("hr/b", "rain")])
        wait([second], timeout=0.5)
        go_on.set()
        assert (first.result(10), second.result(10)) == ((1, 1), 2)
    other.close()


def test_a_source_cannot_be_inside_another_one(store):
    with pytest.raises(ValueError, match="slash"):
        store.sync("hr/old", [document("a", "car")])


def test_files_are_found_whatever_the_case_of_the_extension(tmp_path):
    for name in ("a.md", "B.MD", "c.TXT", "d.pdf"):
        (tmp_path / name).write_text("car")
    (tmp_path / "folder.md").mkdir()
    assert {path.name for path in text_files(tmp_path)} == {"a.md", "B.MD", "c.TXT"}


def test_an_unreadable_folder_is_an_error_and_not_an_empty_one(tmp_path, monkeypatch):
    private = tmp_path / "private"
    private.mkdir()
    scandir = os.scandir

    def denied(path="."):
        if os.fspath(path) == str(private):
            raise PermissionError(path)
        return scandir(path)

    monkeypatch.setattr(os, "scandir", denied)
    with pytest.raises(PermissionError):
        text_files(tmp_path)


def test_a_link_out_of_the_folder_is_not_indexed(tmp_path):
    (tmp_path / "board").mkdir()
    (tmp_path / "staff").mkdir()
    (tmp_path / "board" / "salaries.md").write_text("secret")
    (tmp_path / "staff" / "a.md").write_text("car")
    try:
        (tmp_path / "staff" / "b.md").symlink_to(tmp_path / "board" / "salaries.md")
    except OSError:
        pytest.skip("Windows allows links only to developers")
    assert [path.name for path in text_files(tmp_path / "staff")] == ["a.md"]


def test_a_failed_sync_deletes_nothing(store, embedder, monkeypatch):
    store.sync("hr", [document("a", "car"), document("b", "car")])
    monkeypatch.setattr(embedder, "documents", lambda texts: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        store.sync("hr", [document("a", "storm")])
    assert sorted(found(store, "car", mode=Mode.WORDS)) == ["hr/a", "hr/b"]


def test_a_long_document_appears_once(store):
    store.put([document("long", "car " * 900), document("short", "car")])
    assert sorted(found(store, "car")) == ["long", "short"]


def test_the_reranker_decides_the_order(store):
    class LongestFirst:
        def scores(self, query, texts):
            return [len(text) for text in texts]

    store.put([document("short", "car"), document("long", "car and a storm")])
    assert found(store, "car", mode=Mode.RERANKED, reranker=LongestFirst()) == ["long", "short"]
    assert found(store, "car", set(), mode=Mode.RERANKED, reranker=LongestFirst()) == []


def test_split_covers_every_word_once_or_twice():
    words = [str(i) for i in range(1000)]
    parts = [part.split() for part in split(" ".join(words))]
    assert all(len(part) <= 300 for part in parts)
    assert parts[0][-50:] == parts[1][:50]
    assert list(dict.fromkeys(word for part in parts for word in part)) == words
    assert split("one") == ["one"]


def test_fusion_prefers_what_both_rankings_found():
    a, b, c = (Chunk(i, str(i), "") for i in range(3))
    assert fuse([a, b], [c, b]) == [b, a, c]
