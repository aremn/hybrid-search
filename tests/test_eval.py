import urllib.request
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("interrupted", [True, False], ids=["disconnect", "truncated"])
def test_failed_download_does_not_poison_the_next_run(tmp_path, monkeypatch, interrupted):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from evals.run import load

    folder = tmp_path / "data"

    def download(url, path):
        if fetch.call_count == 1:
            Path(path).write_bytes(b"PK")
            if interrupted:
                raise ConnectionResetError
            return
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("scifact/corpus.jsonl", '{"_id":"a","title":"A","text":"car"}')
            archive.writestr("scifact/queries.jsonl", '{"_id":"q","text":"vehicle"}')
            archive.writestr("scifact/qrels/test.tsv", "query-id\tcorpus-id\tscore\nq\ta\t1\n")

    with patch.object(urllib.request, "urlretrieve", side_effect=download) as fetch:
        with pytest.raises(ConnectionResetError if interrupted else zipfile.BadZipFile):
            load("scifact", folder)
        documents, questions, relevant = load("scifact", folder)
        assert [doc.id for doc in documents] == ["a"]
        assert questions == {"q": "vehicle"}
        assert relevant == {"q": {"a": 1}}
        assert load("scifact", folder) == (documents, questions, relevant)
        assert fetch.call_count == 2
