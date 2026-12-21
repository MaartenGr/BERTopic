import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest

from bertopic._topics import Keywords, StructuredJSON, Topic
from bertopic.backend import BaseEmbedder
from bertopic.cli import _session as session
from bertopic.cli._format import (
    INLINE_LIMIT_BYTES,
    emit_or_save,
    format_representation,
    parse_int_list,
    parse_stop_words,
    pick_distinct_excerpts,
)
from bertopic.cli._session import (
    default_sweep_sizes,
    load_column,
    prepare_session,
    read_session,
    replace_directory,
    save_model,
)


def test_doc_loaders_and_default_sweep_sizes(tmp_path):
    jsonl = tmp_path / "a.jsonl"
    jsonl.write_text('{"text": "first"}\n\n{"text": null}\n', encoding="utf-8")
    assert load_column(jsonl, "text") == ["first", ""]

    # Non-object JSONL rows raise ValueError with the line number instead of TypeError
    for bad_row in ("null", "[1, 2]", '"plain"'):
        bad_jsonl = tmp_path / "bad.jsonl"
        bad_jsonl.write_text(f'{{"text": "ok"}}\n{bad_row}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="Line 2"):
            load_column(bad_jsonl, "text")

    # CSV and TSV handle a UTF-8 BOM and restore csv.field_size_limit on success and failure
    initial_limit = csv.field_size_limit()
    csv_path = tmp_path / "a.csv"
    csv_path.write_text("text,id\nhello,1\nworld,2\n", encoding="utf-8-sig")
    assert load_column(csv_path, "text") == ["hello", "world"]
    assert csv.field_size_limit() == initial_limit

    tsv_path = tmp_path / "a.tsv"
    tsv_path.write_text("id\tbody\n1\talpha\n2\tbeta\n", encoding="utf-8-sig")
    assert load_column(tsv_path, "body") == ["alpha", "beta"]
    with pytest.raises(ValueError, match="Available"):
        load_column(csv_path, "missing")
    assert csv.field_size_limit() == initial_limit

    txt_path = tmp_path / "a.txt"
    txt_path.write_text("one\u2028still-one\ntwo\nthree\n", encoding="utf-8")
    assert load_column(txt_path, "text") == ["one\u2028still-one", "two", "three"]
    with pytest.raises(ValueError, match="--id-col"):
        load_column(txt_path, "id", as_text=False)

    # Stop words treat leading '@' as a literal token rather than a file path
    assert parse_stop_words(None) is None
    assert parse_stop_words("none") is None
    assert parse_stop_words(" , ") is None
    assert parse_stop_words("English") == "english"
    assert parse_stop_words("foo, @user, bar") == ["foo", "@user", "bar"]

    with pytest.raises(ValueError, match="Available"):
        load_column(jsonl, "missing")
    with pytest.raises(ValueError, match="Unsupported"):
        load_column(tmp_path / "a.xml", "text")
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No documents"):
        load_column(empty, "text")

    assert default_sweep_sizes(20) == [5]
    assert default_sweep_sizes(1_225) == [5, 10, 20, 40]
    assert default_sweep_sizes(18_331) == [10, 20, 40, 80]
    assert default_sweep_sizes(45_392) == [25, 50, 100, 200]
    assert default_sweep_sizes(117_592) == [60, 120, 240, 480]
    assert default_sweep_sizes(1_000_000) == [500, 1000, 2000, 4000]


def test_read_session_validates_schema(tmp_path):
    with pytest.raises(FileNotFoundError, match="bertopic prepare"):
        read_session(tmp_path)

    session_path = tmp_path / "session.json"
    session_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        read_session(tmp_path)

    session_path.write_text(json.dumps({"docs": "docs.jsonl", "text_col": ""}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing or invalid"):
        read_session(tmp_path)

    session_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        read_session(tmp_path)

    session_path.write_text(json.dumps({"docs": 123}), encoding="utf-8")
    with pytest.raises(ValueError, match="docs"):
        prepare_session(tmp_path)

    valid = {"docs": "docs.jsonl", "text_col": "text", "embeddings": "emb.npy"}
    session_path.write_text(json.dumps(valid), encoding="utf-8")
    assert read_session(tmp_path) == valid


def test_replace_directory_and_save_model_preserve_live_model_on_failure(tmp_path, monkeypatch):
    target = tmp_path / "model"
    target.mkdir()
    (target / "keep.txt").write_text("original", encoding="utf-8")
    (target / "stale.txt").write_text("old", encoding="utf-8")
    unrelated_backup = tmp_path / "model.old"
    unrelated_backup.mkdir()
    (unrelated_backup / "user.txt").write_text("untouched", encoding="utf-8")

    # Successful swap drops stale files and leaves an unrelated model.old directory alone
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "keep.txt").write_text("updated", encoding="utf-8")
    replace_directory(staging, target)
    assert (target / "keep.txt").read_text(encoding="utf-8") == "updated"
    assert not (target / "stale.txt").exists()
    assert (unrelated_backup / "user.txt").read_text(encoding="utf-8") == "untouched"

    class _StubModel:
        def save(self, path: str, **kwargs) -> None:
            out = Path(path)
            out.mkdir(parents=True, exist_ok=True)
            (out / "keep.txt").write_text("new", encoding="utf-8")

    # Failure while moving staging into place restores the previous live model and removes model.tmp
    original_rename = Path.rename

    def fail_staging_rename(self: Path, destination: Path) -> Path:
        if self.name == "model.tmp":
            raise PermissionError("locked")
        return original_rename(self, destination)

    monkeypatch.setattr(Path, "rename", fail_staging_rename)
    with pytest.raises(PermissionError, match="locked"):
        save_model(_StubModel(), tmp_path, None)
    assert (target / "keep.txt").read_text(encoding="utf-8") == "updated"
    assert not (tmp_path / "model.tmp").exists()

    # Failure while moving the live model aside also leaves it intact and removes model.tmp
    def fail_target_rename(self: Path, destination: Path) -> Path:
        if self == target:
            raise PermissionError("open handle")
        return original_rename(self, destination)

    monkeypatch.setattr(Path, "rename", fail_target_rename)
    with pytest.raises(PermissionError, match="open handle"):
        save_model(_StubModel(), tmp_path, None)
    assert (target / "keep.txt").read_text(encoding="utf-8") == "updated"
    assert not (tmp_path / "model.tmp").exists()


def test_prepare_session_invalidates_cache_on_in_place_edits(tmp_path, monkeypatch):
    docs_path = tmp_path / "docs.txt"
    docs_path.write_text("alpha one\nbeta two\ngamma three\n", encoding="utf-8")
    session_dir = tmp_path / "sess"
    embed_calls: list[str | None] = []
    reduce_calls: list[int] = []

    class _StubEmbedder(BaseEmbedder):
        def __init__(self, name: str | None):
            self._hf_model = name or "default-model"

        def embed(self, documents, verbose: bool = False) -> np.ndarray:
            embed_calls.append(self._hf_model)
            return np.full((len(documents), 4), float(len(embed_calls)), dtype=np.float32)

    def fake_reduce(embeddings: np.ndarray, umap_params: dict) -> np.ndarray:
        reduce_calls.append(len(embeddings))
        return embeddings[:, :2]

    monkeypatch.setattr(session, "load_embedding_model", _StubEmbedder)
    monkeypatch.setattr(session, "reduce_embeddings", fake_reduce)

    prepare_session(session_dir, docs_arg=str(docs_path), model="custom-model")
    assert embed_calls == ["custom-model"] and reduce_calls == [3]

    # Unchanged file reuses both cached embeddings and cached UMAP coordinates
    prepare_session(session_dir)
    assert embed_calls == ["custom-model"] and reduce_calls == [3]

    # Same-length in-place edit invalidates both caches and keeps the session's model name
    previous_stat = docs_path.stat()
    docs_path.write_text("delta one\nbeta two\ngamma three\n", encoding="utf-8")
    os.utime(docs_path, ns=(previous_stat.st_atime_ns, previous_stat.st_mtime_ns + 1_000_000))
    prepare_session(session_dir)
    assert embed_calls == ["custom-model", "custom-model"] and reduce_calls == [3, 3]

    # External embeddings edited in place trigger a fresh UMAP run without copying the file
    external_emb = tmp_path / "ext.npy"
    np.save(external_emb, np.ones((3, 4), dtype=np.float32))
    prepare_session(session_dir, embeddings_arg=str(external_emb))
    assert len(reduce_calls) == 3
    emb_stat = external_emb.stat()
    np.save(external_emb, np.full((3, 4), 2.0, dtype=np.float32))
    os.utime(external_emb, ns=(emb_stat.st_atime_ns, emb_stat.st_mtime_ns + 1_000_000))
    prepare_session(session_dir)
    assert len(reduce_calls) == 4
    assert len(embed_calls) == 2

    # A Python-handoff session.json without fingerprint fields still reuses cached arrays
    config = read_session(session_dir)
    config.pop("docs_stat")
    config.pop("embeddings_stat")
    session.write_session(session_dir, config)
    prepare_session(session_dir)
    assert len(reduce_calls) == 4 and len(embed_calls) == 2


def test_format_helpers_structured_json_and_stale_spill(tmp_path, capsys):
    topic = Topic(
        id=0,
        representations={
            "Main": Keywords([("space", 1.0), ("", 0.0), ("orbit", 0.5), ("moon", 0.2)]),
            "Meta": StructuredJSON({"label": "Space", "tone": "neutral"}),
        },
    )
    assert format_representation(topic, "Main", 2) == "space, orbit"
    assert format_representation(topic, "Meta", 2) == '{"label": "Space", "tone": "neutral"}'
    assert format_representation(topic, "Missing", 2) == ""

    assert pick_distinct_excerpts(["alpha", "beta"], 0, 20, set()) == []
    assert parse_int_list("5, 10, 20", "--sweep-sizes") == [5, 10, 20]
    for bad in ("", " , ", "5, abc", "5.5"):
        with pytest.raises(ValueError, match="--sweep-sizes"):
            parse_int_list(bad, "--sweep-sizes")

    spill_path = tmp_path / "last_apply.md"
    large_text = "x" * (INLINE_LIMIT_BYTES + 10) + "\n"
    emit_or_save(large_text, spill_path, ["Header"])
    out = capsys.readouterr().out
    assert "Header" in out and str(spill_path.resolve()) in out
    assert spill_path.read_text(encoding="utf-8") == large_text

    # A subsequent inline output deletes the stale spilled file unless always_write is set
    emit_or_save("short\n", spill_path, ["Header"])
    assert capsys.readouterr().out == "short\n"
    assert not spill_path.exists()

    emit_or_save("short\n", spill_path, ["Header"], always_write=True)
    assert capsys.readouterr().out == "short\n"
    assert spill_path.read_text(encoding="utf-8") == "short\n"
