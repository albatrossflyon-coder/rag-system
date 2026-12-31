"""Card 5841: badly saved files must not stop the whole program from starting."""

import json
import logging
import tempfile
from pathlib import Path

import pytest

from src.ingestion.corpus_loader import CorpusLoader


def _write(corpus, name, data):
    path = corpus / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else str(data).encode("utf-8"))
    return path


def _make_loader(files):
    tmp = Path(tempfile.mkdtemp())
    corpus = tmp / "corpus"
    corpus.mkdir()
    for name, data in files.items():
        _write(corpus, name, data)
    return corpus, CorpusLoader(str(corpus))


def test_bad_utf8_markdown_does_not_stop_loading(tmp_path, caplog):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "bad.md").write_bytes(b"Hello caf\xe9\n")
    (corpus / "good.md").write_text("# Good\n")
    loader = CorpusLoader(str(corpus))
    with caplog.at_level(logging.WARNING):
        docs = loader.load_markdown()
    assert {d["source"] for d in docs} == {"bad.md", "good.md"}
    assert any("bad.md" in r.getMessage() for r in caplog.records)
    bad = [d for d in docs if d["source"] == "bad.md"][0]
    assert "�" in bad["content"]
    assert [d for d in docs if d["source"] == "good.md"][0]["content"] == "# Good\n"


def test_json_list_with_non_dict_item_is_left_out(tmp_path, caplog):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "jobs.json").write_text(json.dumps(["x", {"text": "keep", "metadata": {}}]))
    loader = CorpusLoader(str(corpus))
    with caplog.at_level(logging.WARNING):
        docs = loader.load_json()
    assert len(docs) == 1
    assert docs[0]["content"] == "keep"
    assert docs[0]["source"] == "jobs.json#1"


def test_json_item_with_null_text_and_metadata_is_left_out(tmp_path, caplog):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "jobs.json").write_text(json.dumps([{"text": None, "metadata": None}]))
    loader = CorpusLoader(str(corpus))
    with caplog.at_level(logging.WARNING):
        docs = loader.load_json()
    assert docs == []


def test_json_sources_use_relative_path_with_slashes(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "x").mkdir()
    (corpus / "y").mkdir()
    (corpus / "x" / "a.json").write_text(json.dumps([{"text": "A", "metadata": {}}]))
    (corpus / "y" / "a.json").write_text(json.dumps([{"text": "B", "metadata": {}}]))
    loader = CorpusLoader(str(corpus))
    docs = loader.load_json()
    assert len(docs) == 2
    assert {d["source"] for d in docs} == {"x/a.json#0", "y/a.json#0"}


def test_markdown_bom_does_not_lose_heading(tmp_path, caplog):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "bom.md").write_bytes(b"\xef\xbb\xbf# Heading\nbody\n")
    loader = CorpusLoader(str(corpus))
    docs = loader.load_markdown()
    assert len(docs) == 1
    assert docs[0]["content"].startswith("# Heading\n")


def test_good_file_loaded_next_to_bad_json(tmp_path, caplog):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "bad.json").write_bytes(b"{not valid")
    (corpus / "good.json").write_text(json.dumps([{"text": "ok", "metadata": {}}]))
    loader = CorpusLoader(str(corpus))
    with caplog.at_level(logging.WARNING):
        docs = loader.load_json()
    assert len(docs) == 1
    assert docs[0]["content"] == "ok"
    assert any("bad.json" in r.getMessage() for r in caplog.records)
