import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

from bertopic._topics import Keywords, StructuredJSON, Topic
from bertopic.backend import BaseEmbedder
from bertopic.cli import _session as session
from bertopic.cli import build_parser, main
from bertopic.cli._format import (
    INLINE_LIMIT_BYTES,
    emit_or_save,
    format_outlier_preview,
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


def _write_synthetic_corpus(directory: Path, *, long_docs: bool = False) -> tuple[Path, Path]:
    """Write a 60-document JSONL corpus (3 tight clusters, 1 duplicate) and aligned 8D embeddings."""
    rng = np.random.default_rng(7)
    themes = [
        ("space rocket orbit shuttle planet launch satellite moon", 0),
        ("hockey puck skates goalie rink arena stadium match", 1),
        ("garden flower soil forest leaves roots petals bloom", 2),
    ]
    docs = []
    vectors = []
    for words, axis in themes:
        tokens = words.split()
        for index in range(20):
            text = f"{tokens[index % 8]} {tokens[(index + 1) % 8]} {words} item{axis}{index}"
            if long_docs:
                text = f"{text} " + " ".join([words] * 3)
            if axis == 0 and index == 19:
                text = docs[0]
            docs.append(text)
            vector = np.zeros(8, dtype=np.float32)
            vector[axis] = 1.0
            vector += rng.normal(0.0, 0.03, size=8).astype(np.float32)
            vectors.append(vector)

    docs_path = directory / "docs.jsonl"
    with docs_path.open("w", encoding="utf-8") as handle:
        for index, text in enumerate(docs):
            handle.write(json.dumps({"id": 100 + index, "body": text}) + "\n")

    emb_path = directory / "embeddings.npy"
    np.save(emb_path, np.vstack(vectors))
    return docs_path, emb_path


class _KeywordEmbedder(BaseEmbedder):
    """Deterministic 8D embedder aligned with `_write_synthetic_corpus` theme axes."""

    _THEMES = (
        {"space", "rocket", "orbit", "shuttle", "planet", "launch", "satellite", "moon"},
        {"hockey", "puck", "skates", "goalie", "rink", "arena", "stadium", "match"},
        {"garden", "flower", "soil", "forest", "leaves", "roots", "petals", "bloom"},
    )

    def __init__(self, name: str | None = None):
        super().__init__()
        self._hf_model = name or "google/embeddinggemma-2"

    def embed(self, documents, verbose: bool = False) -> np.ndarray:
        vectors = np.full((len(documents), 8), 0.01, dtype=np.float32)
        for row_index, text in enumerate(documents):
            tokens = set(text.lower().split())
            for axis, words in enumerate(self._THEMES):
                if tokens & words:
                    vectors[row_index, axis] += 1.0
        return vectors


def _prepare_session(tmp_path: Path, capsys, *extra_args: str, long_docs: bool = False) -> Path:
    docs_path, emb_path = _write_synthetic_corpus(tmp_path, long_docs=long_docs)
    session_dir = tmp_path / "sess"
    argv = [
        "--session",
        str(session_dir),
        "prepare",
        str(docs_path),
        "--text-col",
        "body",
        "--embeddings",
        str(emb_path),
        "--min-cluster-size",
        "10",
        *extra_args,
    ]
    assert main(argv) == 0
    capsys.readouterr()
    return session_dir


def _apply_plan(monkeypatch, plan: object, *extra_args: str) -> int:
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(plan)))
    return main([*extra_args, "apply", "-"])


def _read_saved(session_dir: Path) -> dict:
    return json.loads((session_dir / "model" / "topics.json").read_text(encoding="utf-8"))


def test_parser_exposes_only_four_commands_and_minimal_flags():
    parser = build_parser()
    subparsers_action = next(
        action for action in parser._actions if hasattr(action, "choices") and action.choices
    )
    assert sorted(subparsers_action.choices) == ["apply", "export", "prepare", "show"]

    show_defaults = parser.parse_args(["show", "0"])
    assert (show_defaults.docs, show_defaults.sample, show_defaults.max_chars) == (1, 3, 100)
    assert (show_defaults.aspect, show_defaults.words, show_defaults.history) == ("Main", 6, False)

    for removed_flag in (
        ["prepare", "--n-neighbors", "5"],
        ["prepare", "--n-components", "2"],
        ["prepare", "--min-dist", "0.1"],
        ["prepare", "--low-memory"],
        ["prepare", "--sweep"],
        ["prepare", "--sweep-samples", "2,5"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(removed_flag)


def test_prepare_show_and_export_round_trip(tmp_path, capsys, monkeypatch):
    from bertopic import BERTopic

    docs_path, emb_path = _write_synthetic_corpus(tmp_path)
    session_dir = tmp_path / "sess"

    # Initial prepare caches UMAP, sweeps with c-TF-IDF largest-cluster words, fits, and writes digest.md
    code = main(
        [
            "--session",
            str(session_dir),
            "prepare",
            str(docs_path),
            "--text-col",
            "body",
            "--embeddings",
            str(emb_path),
            "--stop-words",
            "english",
            "--sweep-sizes",
            "5,10",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "Loaded 60 docs (0 empty, 1 exact duplicates" in captured.out
    assert "largest_cluster_words" in captured.out
    assert "eom" in captured.out and "leaf" in captured.out
    assert "min_cluster_size=10, min_samples=None, selection=eom" in captured.out
    assert "Docs: 60 | Topics: 3 |" in captured.out and "Unlabeled: 3 | Inversions: 0" in captured.out
    assert "Closest pairs (centered cosine, median " in captured.out and captured.out.count("<->") == 3
    assert "Spread-out and large topics (centered cosine, median " in captured.out
    assert "coh" not in captured.out
    assert "pass --model" in captured.err
    topic_row = next(line for line in captured.out.splitlines() if line.startswith("T0 | "))
    assert topic_row.count(" ; ") == 2
    assert (session_dir / "digest.md").is_file()
    assert not (session_dir / "embeddings.npy").exists()
    assert not (session_dir / "docs.jsonl").exists()

    meta = read_session(session_dir)
    assert meta["embeddings"] == str(emb_path.resolve())
    assert meta["embedding_model"] is None
    assert meta["stop_words"] == "english"
    reduced_mtime = (session_dir / "reduced.npy").stat().st_mtime_ns

    # Refit reuses cached UMAP and stop_words, clears stale spilled files, and records --model
    (session_dir / "last_apply.md").write_text("stale", encoding="utf-8")
    (session_dir / "show_deadbeef.md").write_text("stale", encoding="utf-8")
    code = main(
        [
            "prepare",
            "--session",
            str(session_dir),
            "--min-cluster-size",
            "12",
            "--model",
            "sentence-transformers/all-MiniLM-L6-v2",
        ]
    )
    assert code == 0
    refit_out = capsys.readouterr().out
    assert "## Sweep" not in refit_out and "min_cluster_size=12" in refit_out
    assert (session_dir / "reduced.npy").stat().st_mtime_ns == reduced_mtime
    assert not (session_dir / "last_apply.md").exists()
    assert not (session_dir / "show_deadbeef.md").exists()
    config = json.loads((session_dir / "model" / "config.json").read_text(encoding="utf-8"))
    ctfidf_cfg = json.loads((session_dir / "model" / "ctfidf_config.json").read_text(encoding="utf-8"))
    assert config["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert config["min_topic_size"] == 12
    assert ctfidf_cfg["vectorizer_model"]["params"]["stop_words"] == "english"

    # Passing --stop-words none explicitly clears the saved stop words
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))
    assert main(["prepare", "--min-cluster-size", "12", "--stop-words", "none"]) == 0
    capsys.readouterr()
    assert read_session(session_dir)["stop_words"] is None

    # Show prints compact table, topic details, and history
    assert main(["show", "--words", "3"]) == 0
    table_lines = capsys.readouterr().out.splitlines()
    assert "Topics: 3" in table_lines[0] and table_lines[1].split() == ["id", "count", "words"]
    assert len(table_lines) == 5

    assert main(["show", "0", "1", "--docs", "2", "--max-chars", "25", "--sample", "2"]) == 0
    show_lines = capsys.readouterr().out.splitlines()
    rep_lines = [line.split("rep: ", 1)[1] for line in show_lines if line.startswith("  rep: ")]
    sample_lines = [line for line in show_lines if line.startswith("  sample[")]
    assert len(rep_lines) == 4 and all(len(doc) <= 25 for doc in rep_lines)
    assert len(sample_lines) == 4

    assert main(["show", "--history"]) == 0
    assert "1. fit" in capsys.readouterr().out

    # Export copies only the model, verifies reload, writes aligned assignments, and keeps session by default
    export_dir = tmp_path / "exported"
    jsonl_out = tmp_path / "assignments.jsonl"
    csv_out = tmp_path / "assignments.csv"
    assert main(["export", str(export_dir), "--assignments", str(jsonl_out), "--id-col", "id"]) == 0
    assert "Verified reload: 60 docs, 3 topics, 0 outliers, 3 unlabeled." in capsys.readouterr().out
    assert session_dir.is_dir()

    # Re-exporting over an existing destination removes stale files
    (export_dir / "stale.txt").write_text("leftover", encoding="utf-8")
    assert main(["export", str(export_dir), "--assignments", str(csv_out)]) == 0
    capsys.readouterr()
    assert not (export_dir / "stale.txt").exists()

    for expected in ("topics.json", "topic_embeddings.safetensors", "ctfidf.safetensors"):
        assert (export_dir / expected).exists()
    for forbidden in ("session.json", "embeddings.npy", "reduced.npy", "digest.md", "docs.jsonl"):
        assert not (export_dir / forbidden).exists()

    loaded = BERTopic.load(str(export_dir), embedding_model=BaseEmbedder())
    loaded.topics.check()
    predicted, _ = loaded.transform(["space rocket", "hockey puck"], embeddings=np.load(emb_path)[[0, 20]])
    assert list(predicted) == [loaded.topics_[0], loaded.topics_[20]]
    rows = [json.loads(line) for line in jsonl_out.read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in rows] == list(range(100, 160))
    assert [row["topic"] for row in rows] == loaded.topics_
    with csv_out.open(encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 60 and csv_rows[0]["id"] == "0"
    assert [int(row["topic"]) for row in csv_rows] == loaded.topics_

    # Changing --seed recomputes reduced.npy and updates session.json
    assert main(["prepare", "--seed", "7", "--min-cluster-size", "10"]) == 0
    capsys.readouterr()
    assert read_session(session_dir)["umap"]["random_state"] == 7
    assert (session_dir / "reduced.npy").stat().st_mtime_ns != reduced_mtime

    # Replacing --embeddings without --model clears the recorded model name
    alt_emb = tmp_path / "alt_embeddings.npy"
    np.save(alt_emb, np.load(emb_path))
    assert main(["prepare", "--embeddings", str(alt_emb), "--min-cluster-size", "10"]) == 0
    capsys.readouterr()
    assert read_session(session_dir)["embedding_model"] is None

    # Switching docs resets saved stop_words when --stop-words is omitted
    assert main(["prepare", "--min-cluster-size", "10", "--stop-words", "english"]) == 0
    capsys.readouterr()
    alt_docs = tmp_path / "alt_docs.jsonl"
    alt_docs.write_text(docs_path.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["prepare", str(alt_docs), "--embeddings", str(alt_emb), "--min-cluster-size", "10"]) == 0
    capsys.readouterr()
    assert read_session(session_dir)["stop_words"] is None


def test_prepare_sweep_options_validation_and_long_docs(tmp_path, capsys, monkeypatch):
    from bertopic.cli import _diagnostics as cli_diagnostics
    from bertopic.cli import _prepare as cli_prepare

    session_dir = _prepare_session(tmp_path, capsys, long_docs=True)
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))

    # Long-text corpus uses a single 90-char excerpt per topic instead of 3 short excerpts
    digest = (session_dir / "digest.md").read_text(encoding="utf-8")
    topic_row = next(line for line in digest.splitlines() if line.startswith("T0 | "))
    excerpt = topic_row.rsplit(" | ", 1)[1]
    assert " ; " not in excerpt and len(excerpt) <= 90

    # prepare computes mean_centroid_similarity only once via diagnose_topics
    calls = 0
    real_mean_sim = cli_diagnostics.mean_centroid_similarity

    def counting_mean_sim(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_mean_sim(*args, **kwargs)

    monkeypatch.setattr(cli_diagnostics, "mean_centroid_similarity", counting_mean_sim)
    # --selection and --min-samples without --min-cluster-size respect --sweep-sizes and skip <3-topic rows
    assert main(["prepare", "--selection", "leaf", "--min-samples", "2", "--sweep-sizes", "10,50"]) == 0
    out = capsys.readouterr().out
    assert calls == 1
    assert "min_cluster_size=10, min_samples=2, selection=leaf" in out
    assert "## Sweep" in out
    header = next(line for line in out.splitlines() if "largest_cluster_words" in line)
    assert header.split() == [
        "size",
        "samples",
        "method",
        "topics",
        "outliers",
        "min/med/max",
        "largest_cluster_words",
    ]

    # Empty-vocabulary corpus renders "-" for largest_cluster_words in the sweep helper
    umap_coords = np.load(session_dir / "reduced.npy")
    sweep_lines, _ = cli_prepare._run_sweep(["the and of"] * 60, umap_coords, "english", [10], None, ["eom"])
    assert sweep_lines[1].rstrip().endswith("-")

    # Invalid sizes and samples fail before touching a new session directory
    fresh = tmp_path / "never_created"
    for argv in [
        ["--session", str(fresh), "prepare", "--min-cluster-size", "1"],
        ["--session", str(fresh), "prepare", "--min-samples", "0"],
        ["--session", str(fresh), "prepare", "--sweep-sizes", "1,10"],
        ["--session", str(fresh), "prepare", "--sweep-sizes", ""],
        ["--session", str(fresh), "prepare", "--sweep-sizes", "abc"],
    ]:
        assert main(argv) == 1, argv
        assert "Error:" in capsys.readouterr().err
    assert not fresh.exists()


def test_prepare_embeds_via_default_text_backend_and_caches(tmp_path, monkeypatch, capsys):
    import bertopic.backend._utils as backend_utils

    docs_path, emb_path = _write_synthetic_corpus(tmp_path)
    vectors = np.load(emb_path)
    calls = []
    verbose_flags = []

    class StubBackend:
        def __init__(self, name):
            self._hf_model = name or "google/embeddinggemma-2"

        def embed_documents(self, docs, verbose=False):
            verbose_flags.append(verbose)
            return vectors[: len(docs)]

    def fake_select_backend(embedding_model=None, **kwargs):
        calls.append(embedding_model)
        return StubBackend(embedding_model)

    monkeypatch.setattr(backend_utils, "select_backend", fake_select_backend)
    session_dir = tmp_path / "sess"
    base_args = ["--session", str(session_dir), "prepare"]

    assert main([*base_args, str(docs_path), "--text-col", "body", "--min-cluster-size", "10"]) == 0
    assert calls == [None]
    assert (session_dir / "embeddings.npy").is_file()
    assert read_session(session_dir)["embedding_model"] == "google/embeddinggemma-2"

    # Re-running without --model reuses cached embeddings; passing a new --model recomputes them
    assert main([*base_args, "--min-cluster-size", "10"]) == 0
    assert calls == [None]
    assert main([*base_args, "--model", "org/other-model", "--min-cluster-size", "10"]) == 0
    assert calls == [None, "org/other-model"]
    assert read_session(session_dir)["embedding_model"] == "org/other-model"
    assert verbose_flags == [True, True]
    out = capsys.readouterr().out
    assert "Embedding 60 docs with google/embeddinggemma-2..." in out
    assert "Embedding 60 docs with org/other-model..." in out

    # --clean removes session-owned cached embeddings.npy once exported
    export_dir = tmp_path / "exported"
    assert main(["--session", str(session_dir), "export", str(export_dir), "--clean"]) == 0
    capsys.readouterr()
    assert not session_dir.exists()
    assert (export_dir / "topics.json").is_file()


def test_lazy_import_and_cli_skip_heavy_imports(tmp_path, capsys):
    """CLI parsing stays stdlib-only, and non-embedding commands skip torch, transformers, and UMAP."""
    session_dir = _prepare_session(tmp_path, capsys)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps({"delete": [2], "labels": {"0": "First"}, "check": True, "no_embed": True}),
        encoding="utf-8",
    )
    export_dir = tmp_path / "fast_export"
    script = f"""
import sys
from bertopic.cli import build_parser, main
parser = build_parser()
assert "prepare" in parser.format_help()
assert "numpy" not in sys.modules and "bertopic._bertopic" not in sys.modules

for argv in [
    ["--session", {str(session_dir)!r}, "show"],
    ["--session", {str(session_dir)!r}, "show", "0", "--sample", "1"],
    ["--session", {str(session_dir)!r}, "show", "--history"],
    ["--session", {str(session_dir)!r}, "apply", {str(plan_path)!r}],
    ["--session", {str(session_dir)!r}, "export", {str(export_dir)!r}],
]:
    assert main(argv) == 0, argv
heavy = ("torch", "transformers", "sentence_transformers", "umap", "numba", "great_tables")
loaded = [name for name in heavy if name in sys.modules]
assert not loaded, f"Loaded heavy modules: {{loaded}}"
"""
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr


def test_apply_chained_plan_order_diff_and_sort_mapping(tmp_path, capsys, monkeypatch):
    from bertopic import BERTopic

    session_dir = _prepare_session(tmp_path, capsys, "--model", "org/stub")
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))

    # Round 1: split 0 and 2, label untouched 1, and drop a word so diff proves post-update keywords
    plan_file = tmp_path / "round1.json"
    plan_file.write_text(
        json.dumps(
            {
                "split": {"0": 2, "2": 2},
                "update": {"extra_stop_words": ["rocket", "puck", "flower"]},
                "labels": {"1": "Kept Topic"},
            }
        ),
        encoding="utf-8",
    )
    assert main(["apply", str(plan_file)]) == 0
    out = capsys.readouterr().out
    assert "T0 -> T3, T4" in out and "T2 -> T5, T6" in out
    assert "rep:" in out and "sample:" in out
    child_keyword_lines = [line for line in out.splitlines() if re.match(r"^    T\d+ \(n=", line)]
    assert len(child_keyword_lines) == 4
    assert all(word not in line for line in child_keyword_lines for word in ("rocket", "puck", "flower"))
    assert "Closest remaining pairs (centered cosine, median " in out
    assert "Other unlabeled" not in out
    assert sorted(int(key) for key in _read_saved(session_dir)["topics"]) == [1, 3, 4, 5, 6]

    # Round 2: merge [1, 3] (clears T1's label), delete 4, print outlier preview
    assert _apply_plan(monkeypatch, {"merge": [[1, 3]], "delete": [4, 4]}) == 0
    out2 = capsys.readouterr().out
    assert "T1 (" in out2 and "label cleared" in out2
    assert "Deleted [4]; outliers now " in out2
    assert "Outlier best-match centered cosine p10/p25/p50/p75/p90:" in out2
    assert _read_saved(session_dir)["topics"]["1"]["custom_label"] is None

    # Round 3: label before sort, verify sort prints the old->new ID mapping
    assert (
        _apply_plan(
            monkeypatch,
            {
                "labels": {"-1": "Outliers", "1": "Merged One", "5": "Child Five", "6": "Child Six"},
                "sort": True,
                "check": True,
                "no_embed": True,
            },
        )
        == 0
    )
    out3 = capsys.readouterr().out
    assert "Sorted: renumbered 3 topic(s) (" in out3 and "T1->T0" in out3
    assert "Check OK: 0 error(s), 0 warning(s)." in out3
    loaded = BERTopic.load(str(session_dir / "model"), embedding_model=BaseEmbedder())
    loaded.topics.check()
    assert loaded.topics.topic_ids() == [-1, 0, 1, 2]
    assert loaded.topics[0].custom_label == "Merged One"
    assert loaded.topics[-1].custom_label == "Outliers"

    # Merging into -1 preserves -1's custom label and must not report "(label cleared)"
    assert _apply_plan(monkeypatch, {"merge": [[-1, 2]]}) == 0
    out4 = capsys.readouterr().out
    assert "T-1 (" in out4 and "label cleared" not in out4
    assert _read_saved(session_dir)["topics"]["-1"]["custom_label"] == "Outliers"

    # No-op sort on an already-sorted model does not rewrite model/
    mtime_before = (session_dir / "model" / "topics.json").stat().st_mtime_ns
    assert _apply_plan(monkeypatch, {"sort": True}) == 0
    assert "Sorted: renumbered 0 topic(s)." in capsys.readouterr().out
    assert (session_dir / "model" / "topics.json").stat().st_mtime_ns == mtime_before


def test_apply_upfront_validation_and_atomic_save(tmp_path, capsys, monkeypatch):
    from bertopic import BERTopic

    session_dir = _prepare_session(tmp_path, capsys)
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))
    topics_path = session_dir / "model" / "topics.json"
    original_bytes = topics_path.read_bytes()

    # Invalid plans must fail before loading documents or embeddings
    def forbid_load(*args, **kwargs):
        raise AssertionError("Inputs should not be loaded for an invalid plan")

    monkeypatch.setattr(session, "load_documents", forbid_load)
    monkeypatch.setattr(session, "load_embeddings", forbid_load)

    invalid_plans = [
        ["not", "an", "object"],
        {"unknown": 1},
        {"merge": "0,1"},
        {"merge": [[]]},
        {"merge": [[0]]},
        {"merge": [[True, 1]]},
        {"merge": [[0, 0]]},
        {"merge": [[0, 1], [1, 2]]},
        {"merge": [[0, 99]]},
        {"split": [0]},
        {"split": {"0": 1}},
        {"split": {"0": True}},
        {"split": {"0": 2, " 0 ": 3}},
        {"split": {"abc": 2}},
        {"split": {"99": 2}},
        {"split": {"0": 99}},
        {"delete": 1},
        {"delete": [True]},
        {"delete": [-1]},
        {"delete": [99]},
        {"outlier_threshold": -0.1},
        {"outlier_threshold": True},
        {"outlier_threshold": "0.5"},
        {"margin": -0.1},
        {"margin": False},
        {"sort": "false"},
        {"check": 1},
        {"no_embed": "true"},
        {"model": ""},
        {"labels": ["a"]},
        {"labels": {"abc": "Space"}},
        {"labels": {"0": "A", " 0": "B"}},
        {"labels": {"0": 123}},
        {"labels": {"0": "   "}},
        {"labels": {"99": "Missing"}},
        {"update": "bad"},
        {"update": {"bogus": 1}},
        {"update": {"top_n_words": 0}},
        {"update": {"max_features": 0}},
        {"update": {"extra_stop_words": [123]}},
        {"update": {"ngram": [1, 2]}},
        {"update": {"bm25": True}},
        {"update": {"reduce_frequent_words": True}},
        {"update": {"repr": "keybert"}},
        # Cross-step conflicts and missing embedding model for check
        {"merge": [[0, 2]], "labels": {"2": "Gone"}},
        {"split": {"0": 2}, "labels": {"0": "Parent"}},
        {"split": {"0": 2}, "delete": [0]},
        {"delete": [1], "labels": {"1": "Deleted"}},
        {"delete": [0, 1, 2], "outlier_threshold": 0.5},
        {"merge": [[0, 2]], "labels": {"0": "Merged"}, "check": True},
    ]
    for plan in invalid_plans:
        assert _apply_plan(monkeypatch, plan) == 1, plan
        assert "Error:" in capsys.readouterr().err, plan
        assert topics_path.read_bytes() == original_bytes, plan

    # Malformed JSON, NaN/Infinity, and passing a directory return exit 1 with Error:
    for raw in ("{bad json", '{"outlier_threshold": NaN}', '{"margin": Infinity}'):
        monkeypatch.setattr(sys, "stdin", io.StringIO(raw))
        assert main(["apply", "-"]) == 1, raw
        assert "Error:" in capsys.readouterr().err
    assert main(["apply", str(tmp_path)]) == 1
    assert "Error:" in capsys.readouterr().err

    # Merging zero-shot topics tracks the prominent topic's zeroshot_label (not a cleared custom_label)
    from bertopic._topics import Topics, TopicType
    from bertopic.cli import _apply as cli_apply

    zs_topics = Topics(
        topics={
            0: Topic(id=0, nr_documents=2, topic_type=TopicType.ZERO_SHOT, custom_label="Custom"),
            1: Topic(id=1, nr_documents=3, topic_type=TopicType.ZERO_SHOT, zeroshot_label=None),
            2: Topic(id=2, nr_documents=1),
        },
        predictions=[0, 0, 1, 1, 1, 2],
    )
    merge_check = cli_apply._parse_plan(json.dumps({"merge": [[0, 1]], "check": True}))
    cli_apply._validate_plan(merge_check, zs_topics, embedding_model_name=None)
    zs_topics[1].zeroshot_label = "Seed"
    with pytest.raises(ValueError, match="no_embed"):
        cli_apply._validate_plan(merge_check, zs_topics, embedding_model_name=None)

    # Failed save leaves model/ intact and removes model.tmp
    def fail_save(self, path, *args, **kwargs):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "partial").write_text("x", encoding="utf-8")
        raise RuntimeError("disk full")

    monkeypatch.setattr(BERTopic, "save", fail_save)
    with pytest.raises(RuntimeError, match="disk full"):
        _apply_plan(monkeypatch, {"labels": {"0": "Broken"}})
    assert topics_path.read_bytes() == original_bytes
    assert not (session_dir / "model.tmp").exists()


def test_apply_outliers_update_noop_and_mmap(tmp_path, capsys, monkeypatch):
    session_dir = _prepare_session(tmp_path, capsys, "--stop-words", "english")
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))

    mmap_flags: list[bool] = []
    real_load_embs = session.load_embeddings

    def spy_load_embs(config, nr_docs, *, mmap=False):
        mmap_flags.append(mmap)
        return real_load_embs(config, nr_docs, mmap=mmap)

    monkeypatch.setattr(session, "load_embeddings", spy_load_embs)

    # Empty update is a true no-op (no history entry, no embeddings loaded)
    history_before = len(_read_saved(session_dir)["history"])
    assert _apply_plan(monkeypatch, {"update": {}}) == 0
    capsys.readouterr()
    assert len(_read_saved(session_dir)["history"]) == history_before
    assert mmap_flags == []

    # Pure update skips loading embeddings altogether
    assert _apply_plan(monkeypatch, {"update": {"top_n_words": 7, "max_features": 200}}) == 0
    capsys.readouterr()
    assert mmap_flags == []

    # Zero outliers is a clean no-op
    assert _apply_plan(monkeypatch, {"outlier_threshold": 0.5}) == 0
    assert "Outliers: 0 to reassign." in capsys.readouterr().out
    assert mmap_flags == [True]

    # Split and delete one half so outliers strongly match the remaining half (uses mmap=True)
    mmap_flags.clear()
    assert _apply_plan(monkeypatch, {"split": {"0": 2}}) == 0
    capsys.readouterr()
    assert mmap_flags == [True]
    assert _apply_plan(monkeypatch, {"delete": [3]}) == 0
    capsys.readouterr()

    # Threshold moving 0 docs skips update_topics
    history_before = len(_read_saved(session_dir)["history"])
    assert _apply_plan(monkeypatch, {"outlier_threshold": 1.1}) == 0
    assert "reassigned 0" in capsys.readouterr().out
    assert len(_read_saved(session_dir)["history"]) == history_before

    # Combining outlier_threshold and update runs update_topics once and preserves omitted settings
    mmap_flags.clear()
    assert (
        _apply_plan(
            monkeypatch,
            {"outlier_threshold": 0.5, "update": {"extra_stop_words": ["rocket", "puck"]}},
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "remain 0 (0.0%)" in out and "Updated: vocab " in out
    assert mmap_flags == [True]
    saved = _read_saved(session_dir)
    assert len(saved["history"]) == history_before + 1
    assert saved["history"][-1]["action"] == "update_topics"

    config = json.loads((session_dir / "model" / "config.json").read_text(encoding="utf-8"))
    ctfidf_cfg = json.loads((session_dir / "model" / "ctfidf_config.json").read_text(encoding="utf-8"))
    vec_params = ctfidf_cfg["vectorizer_model"]["params"]
    assert config["top_n_words"] == 7 and vec_params["max_features"] == 200
    assert {"the", "rocket", "puck"} <= set(vec_params["stop_words"])
    assert "rocket" not in ctfidf_cfg["vectorizer_model"]["vocab"]

    # extra_stop_words is additive across calls, and max_features: null clears the cap
    assert _apply_plan(monkeypatch, {"update": {"extra_stop_words": "orbit", "max_features": None}}) == 0
    capsys.readouterr()
    vec_params = json.loads((session_dir / "model" / "ctfidf_config.json").read_text(encoding="utf-8"))[
        "vectorizer_model"
    ]["params"]
    assert {"the", "rocket", "puck", "orbit"} <= set(vec_params["stop_words"])
    assert vec_params["max_features"] is None


def test_apply_check_swaps_model_persistence_and_errors(tmp_path, capsys, monkeypatch):
    import bertopic.backend._utils as backend_utils

    session_dir = _prepare_session(tmp_path, capsys)
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))

    saved = _read_saved(session_dir)
    by_theme = {}
    for raw_id, payload in saved["topics"].items():
        words = {word for word, _ in payload["representations"]["Main"]["data"]}
        for theme in ("space", "hockey", "garden"):
            if theme in words:
                by_theme[theme] = int(raw_id)
    space_id, hockey_id, garden_id = by_theme["space"], by_theme["hockey"], by_theme["garden"]

    # Unlabeled model needs no embedder for check
    assert _apply_plan(monkeypatch, {"check": True}) == 0
    out = capsys.readouterr().out
    assert "Check OK: 0 error(s), 1 warning(s)." in out and "3 unlabeled topic(s)" in out

    # Intentionally swap space and hockey; without model or no_embed, check fails
    assert _apply_plan(monkeypatch, {"labels": {str(space_id): "Hockey", str(hockey_id): "Space"}}) == 0
    capsys.readouterr()
    assert _apply_plan(monkeypatch, {"check": True}) == 1
    assert "no_embed" in capsys.readouterr().err

    # Passing top-level "model" checks swaps AND persists the model name for subsequent calls
    monkeypatch.setattr(backend_utils, "select_backend", lambda name=None, **kwargs: _KeywordEmbedder(name))
    assert _apply_plan(monkeypatch, {"check": True, "model": "org/stub", "margin": 0.1}) == 0
    out = capsys.readouterr().out
    assert f"T{space_id} 'Hockey' [" in out and f"matches T{hockey_id} 'Space' [" in out
    assert "(centered cosine " in out
    assert read_session(session_dir)["embedding_model"] == "org/stub"
    saved_config = json.loads((session_dir / "model" / "config.json").read_text(encoding="utf-8"))
    assert saved_config["embedding_model"] == "org/stub"
    assert _apply_plan(monkeypatch, {"check": True}) == 0
    capsys.readouterr()

    # Duplicate label and size inversion warnings still save and exit 0
    assert (
        _apply_plan(monkeypatch, {"labels": {str(garden_id): "Space"}, "check": True, "no_embed": True}) == 0
    )
    assert f"Duplicate label 'Space' on {sorted([hockey_id, garden_id])}" in capsys.readouterr().out
    assert _apply_plan(monkeypatch, {"merge": [[1, 2]], "check": True, "no_embed": True}) == 0
    assert "1 size inversion(s)" in capsys.readouterr().out

    # Stale embeddings and broken Topics.check() report Check FAILED and do not save edits or model override
    short_emb = tmp_path / "short.npy"
    np.save(short_emb, np.zeros((5, 8), dtype=np.float32))
    meta = read_session(session_dir)
    meta["embeddings"] = str(short_emb)
    session.write_session(session_dir, meta)
    assert main(["show"]) == 0
    capsys.readouterr()

    topics_path = session_dir / "model" / "topics.json"
    broken = _read_saved(session_dir)
    broken["topics"]["0"]["nr_documents"] = 999
    topics_path.write_text(json.dumps(broken), encoding="utf-8")
    broken_bytes = topics_path.read_bytes()
    assert (
        _apply_plan(
            monkeypatch,
            {"labels": {"0": "Unsaved"}, "model": "org/unsaved", "check": True, "no_embed": True},
        )
        == 1
    )
    fail_out = capsys.readouterr().out
    assert "Check FAILED" in fail_out and "expected 60" in fail_out and fail_out.count("ERROR:") >= 2
    assert "Changes were not saved" in fail_out
    assert topics_path.read_bytes() == broken_bytes
    assert read_session(session_dir)["embedding_model"] == "org/stub"


def test_output_spills_without_collisions_and_clears_stale_apply(tmp_path, capsys, monkeypatch):
    from bertopic.cli import _format as cli_format

    session_dir = _prepare_session(tmp_path, capsys)
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))
    monkeypatch.setattr(cli_format, "INLINE_LIMIT_BYTES", 200)

    assert main(["prepare", "--min-cluster-size", "10"]) == 0
    prep_out = capsys.readouterr().out
    assert prep_out.strip().endswith(f"written to {(session_dir / 'digest.md').resolve()}.")

    assert main(["show", "0", "--sample", "3"]) == 0
    path_a = Path(re.search(r"written to (.+)\.$", capsys.readouterr().out.strip()).group(1))
    assert main(["show", "1", "--sample", "3"]) == 0
    path_b = Path(re.search(r"written to (.+)\.$", capsys.readouterr().out.strip()).group(1))
    assert path_a != path_b and path_a.is_file() and path_b.is_file()

    assert _apply_plan(monkeypatch, {"split": {"0": 2}, "check": True, "no_embed": True}) == 0
    apply_out = capsys.readouterr().out
    assert "Check OK:" in apply_out and (session_dir / "last_apply.md").is_file()

    # A subsequent inline apply deletes the stale last_apply.md
    monkeypatch.setattr(cli_format, "INLINE_LIMIT_BYTES", 8500)
    assert _apply_plan(monkeypatch, {"labels": {"1": "One"}}) == 0
    capsys.readouterr()
    assert not (session_dir / "last_apply.md").exists()


def test_all_outliers_empty_history_and_user_errors(tmp_path, capsys, monkeypatch):
    docs_path, emb_path = _write_synthetic_corpus(tmp_path)
    session_dir = tmp_path / "sess"

    assert main(["--session", str(session_dir), "show"]) == 1
    assert "bertopic prepare" in capsys.readouterr().err
    assert main(["--session", str(session_dir), "prepare"]) == 1
    assert "bertopic prepare" in capsys.readouterr().err

    bad_emb = tmp_path / "bad.npy"
    np.save(bad_emb, np.zeros((5, 8), dtype=np.float32))
    assert (
        main(
            [
                "--session",
                str(session_dir),
                "prepare",
                str(docs_path),
                "--text-col",
                "body",
                "--embeddings",
                str(bad_emb),
            ]
        )
        == 1
    )
    assert "expected 60" in capsys.readouterr().err
    assert not session_dir.exists()

    # All-outlier model (min_cluster_size=50 on 3 clusters of 20) digests and displays cleanly
    assert (
        main(
            [
                "--session",
                str(session_dir),
                "prepare",
                str(docs_path),
                "--text-col",
                "body",
                "--embeddings",
                str(emb_path),
                "--min-cluster-size",
                "50",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Topics: 0 | Outliers: 60 (100.0%)" in out and "<->" not in out
    assert "Outliers: 60 (no non-outlier topics to match against)." in out

    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))
    assert main(["show", "-1", "--docs", "1", "--sample", "0"]) == 0
    assert "T-1 (n=60)" in capsys.readouterr().out
    assert _apply_plan(monkeypatch, {"outlier_threshold": 0.5}) == 1
    assert "Error:" in capsys.readouterr().err

    # Empty history prints an explicit message instead of blank stdout
    topics_path = session_dir / "model" / "topics.json"
    saved = _read_saved(session_dir)
    saved["history"] = []
    topics_path.write_text(json.dumps(saved), encoding="utf-8")
    assert main(["show", "--history"]) == 0
    assert capsys.readouterr().out.strip() == "History: 0 step(s)."

    existing_file = tmp_path / "file.txt"
    existing_file.write_text("x", encoding="utf-8")
    for argv in [
        ["show", "99"],
        ["show", "--aspect", "Missing"],
        ["show", "0", "--history"],
        ["export", str(session_dir / "model")],
        ["export", str(session_dir / "model" / "nested")],
        ["export", str(session_dir)],
        ["export", str(existing_file)],
        ["export", str(tmp_path / "out"), "--id-col", "id"],
        ["export", str(tmp_path / "out"), "--assignments", str(tmp_path / "a.xml")],
        ["export", str(tmp_path / "out"), "--assignments", ""],
    ]:
        assert main(argv) == 1, argv
        assert "Error:" in capsys.readouterr().err

    # Malformed session.json prints Error: instead of a KeyError traceback
    (session_dir / "session.json").write_text("{}", encoding="utf-8")
    assert _apply_plan(monkeypatch, {"check": True, "no_embed": True}) == 1
    assert "Error:" in capsys.readouterr().err


def test_export_summary_structured_json_reload_and_clean_guards(tmp_path, capsys, monkeypatch):
    session_dir = _prepare_session(tmp_path, capsys, "--model", "org/stub")
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))

    assert (
        _apply_plan(
            monkeypatch,
            {"delete": [2], "labels": {"-1": "Outliers", "0": "Space | Rockets\nCore", "1": "Ice Hockey"}},
        )
        == 0
    )
    capsys.readouterr()

    # Attach a StructuredJSON aspect (as from a Python handoff) and verify show + summary keep its keys
    model = session.load_model(session_dir)
    model.topics[0].representations["Meta"] = StructuredJSON({"label": "Space", "tone": "neutral"})
    session.save_model(model, session_dir, "org/stub")
    assert main(["show", "0", "--sample", "0", "--docs", "0"]) == 0
    assert 'Meta: {"label": "Space", "tone": "neutral"}' in capsys.readouterr().out

    # Passing an existing directory or the export destination to --summary/--assignments fails before copying
    bad_export = tmp_path / "bad_export"
    for bad_summary in (tmp_path, bad_export):
        assert main(["export", str(bad_export), "--summary", str(bad_summary)]) == 1
        assert "Error:" in capsys.readouterr().err
        assert not bad_export.exists()

    dir_csv = tmp_path / "dir.csv"
    dir_csv.mkdir()
    bad_csv_export = tmp_path / "bad_export.csv"
    assert main(["export", str(bad_export), "--assignments", str(dir_csv)]) == 1
    assert "Error:" in capsys.readouterr().err
    assert not bad_export.exists()
    assert main(["export", str(bad_csv_export), "--assignments", str(bad_csv_export)]) == 1
    assert "Error:" in capsys.readouterr().err
    assert not bad_csv_export.exists()

    # Exporting onto or above the current working directory is refused even when the session is elsewhere
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    (work_dir / "keep.txt").write_text("stay", encoding="utf-8")
    monkeypatch.chdir(work_dir)
    for bad_dest in ("", ".", str(tmp_path)):
        assert main(["export", bad_dest]) == 1, bad_dest
        assert "Error:" in capsys.readouterr().err
    assert (work_dir / "keep.txt").read_text(encoding="utf-8") == "stay"
    assert not (work_dir / "topics.json").exists()
    monkeypatch.chdir(tmp_path)

    # --clean refuses when an output, input, or the current working directory sits inside the session
    for argv in [
        ["export", str(session_dir / "out"), "--clean"],
        ["export", str(bad_export), "--assignments", str(session_dir / "a.jsonl"), "--clean"],
        ["export", str(bad_export), "--summary", str(session_dir / "summary.md"), "--clean"],
    ]:
        assert main(argv) == 1, argv
        assert "Error:" in capsys.readouterr().err
        assert session_dir.is_dir() and not bad_export.exists()

    monkeypatch.chdir(session_dir)
    assert main(["--session", ".", "export", str(bad_export), "--clean"]) == 1
    assert "current working directory" in capsys.readouterr().err
    assert session_dir.is_dir() and not bad_export.exists()
    monkeypatch.chdir(tmp_path)

    orig_meta = read_session(session_dir)
    for field, inner_name in (("docs", "user_docs.jsonl"), ("embeddings", "external.npy")):
        session.write_session(session_dir, {**orig_meta, field: str(session_dir / inner_name)})
        assert main(["export", str(bad_export), "--clean"]) == 1
        assert "Error:" in capsys.readouterr().err
        assert session_dir.is_dir() and not bad_export.exists()
    session.write_session(session_dir, orig_meta)

    # Broken model fails reload check without altering an existing destination or removing the session
    existing_dest = tmp_path / "existing_export"
    existing_dest.mkdir()
    (existing_dest / "keep.txt").write_text("previous", encoding="utf-8")
    topics_path = session_dir / "model" / "topics.json"
    good_topics = topics_path.read_text(encoding="utf-8")
    broken = json.loads(good_topics)
    broken["topics"]["0"]["nr_documents"] = 999
    topics_path.write_text(json.dumps(broken), encoding="utf-8")
    assert main(["export", str(existing_dest), "--clean"]) == 1
    assert "Error:" in capsys.readouterr().err
    assert session_dir.is_dir()
    assert (existing_dest / "keep.txt").read_text(encoding="utf-8") == "previous"
    assert not (existing_dest / "topics.json").exists()
    topics_path.write_text(good_topics, encoding="utf-8")

    # --summary writes overview stats and a Markdown table; --clean removes the session after verification
    export_dir = tmp_path / "exported"
    summary_path = tmp_path / "nested" / "summary.md"
    assert main(["export", str(export_dir), "--summary", str(summary_path), "--clean"]) == 0
    out = capsys.readouterr().out
    assert "Verified reload: 60 docs, 2 topics, 20 outliers, 0 unlabeled." in out
    assert not session_dir.exists()

    summary = summary_path.read_text(encoding="utf-8")
    assert "# Topic Model Summary" in summary
    assert "| ID | Count | Share | Label | Main | Meta |" in summary
    assert r"Space \| Rockets Core" in summary
    assert '{"label": "Space", "tone": "neutral"}' in summary
    assert "| -1 | 20 | 33.3% | Outliers |" in summary
    assert "| 1 | 20 | 33.3% | Ice Hockey |" in summary


def test_tqdm_mininterval_default_and_override():
    script = """
import os
from bertopic.cli import _inspect, main

def probe(session_dir, args):
    from tqdm.auto import trange
    with open(os.devnull, "w") as sink:
        bar = trange(1, file=sink)
        print(f"{os.environ.get('TQDM_MININTERVAL')}|{bar.mininterval}")
        bar.close()

_inspect.show = probe
assert main(["show", "--history"]) == 0
print(f"after={os.environ.get('TQDM_MININTERVAL')!r}")
"""
    unset_env = {key: value for key, value in os.environ.items() if key != "TQDM_MININTERVAL"}
    default_run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=unset_env, check=False
    )
    assert default_run.returncode == 0, default_run.stderr
    assert default_run.stdout.splitlines() == ["10|10.0", "after=None"]

    override_run = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**unset_env, "TQDM_MININTERVAL": "2"},
        check=False,
    )
    assert override_run.returncode == 0, override_run.stderr
    assert override_run.stdout.splitlines() == ["2|2.0", "after='2'"]


def test_python_pca_kmeans_handoff(tmp_path, capsys, monkeypatch):
    """A PCA + KMeans model saved from Python with minimal session.json works across CLI commands."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    from bertopic import BERTopic

    docs_path, emb_path = _write_synthetic_corpus(tmp_path)
    docs = load_column(docs_path, "body")
    embeddings = np.load(emb_path)

    topic_model = BERTopic(
        embedding_model=BaseEmbedder(),
        umap_model=PCA(n_components=5, random_state=42),
        hdbscan_model=KMeans(n_clusters=3, random_state=42),
    )
    topic_model.fit_transform(docs, embeddings=embeddings)
    assert -1 not in topic_model.topics

    # Save the documented minimal session.json without docs_stat or embeddings_stat
    session_dir = tmp_path / ".bertopic"
    session_dir.mkdir(parents=True, exist_ok=True)
    topic_model.save(
        str(session_dir / "model"),
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=False,
    )
    session_config = {
        "docs": str(docs_path.resolve()),
        "text_col": "body",
        "embedding_model": None,
        "embeddings": str(emb_path.resolve()),
        "nr_documents": len(docs),
    }
    (session_dir / "session.json").write_text(json.dumps(session_config, indent=2) + "\n", encoding="utf-8")
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))

    # show works with no -1 topic and no file-stat fingerprints
    assert main(["show"]) == 0
    assert "Topics: 3 (plus 0 outliers, 0.0%)" in capsys.readouterr().out

    # outlier_threshold is a clean no-op when the clusterer produced no outliers
    assert _apply_plan(monkeypatch, {"outlier_threshold": 0.5}) == 0
    assert "Outliers: 0 to reassign." in capsys.readouterr().out

    # delete creates -1, and labels, sort, and check succeed in the same pass
    assert (
        _apply_plan(
            monkeypatch,
            {
                "delete": [2],
                "labels": {"-1": "Outliers", "0": "Topic Zero", "1": "Topic One"},
                "sort": True,
                "check": True,
                "no_embed": True,
            },
        )
        == 0
    )
    apply_out = capsys.readouterr().out
    assert "Deleted [2]; outliers now 20." in apply_out
    assert "Closest remaining pairs (cosine, median " in apply_out
    assert "Check OK: 0 error(s), 0 warning(s)." in apply_out

    # export verifies reload and writes a summary covering the created -1 topic
    export_dir = tmp_path / "exported"
    summary_path = tmp_path / "summary.md"
    assert main(["export", str(export_dir), "--summary", str(summary_path)]) == 0
    assert "Verified reload: 60 docs, 2 topics, 20 outliers, 0 unlabeled." in capsys.readouterr().out
    summary = summary_path.read_text(encoding="utf-8")
    assert "| -1 | 20 | 33.3% | Outliers |" in summary

    loaded = BERTopic.load(str(export_dir), embedding_model=BaseEmbedder())
    loaded.topics.check()
    assert loaded.topics.topic_ids() == [-1, 0, 1]
    predicted, _ = loaded.transform(docs[:2], embeddings=embeddings[:2])
    assert len(predicted) == 2 and all(int(topic_id) in loaded.topics for topic_id in predicted)


def test_cli_outlier_matching_uses_centered_cosine(tmp_path, monkeypatch, capsys):
    """CLI outlier preview and apply share centered cosine and fall back to raw cosine for one topic."""
    docs = [
        *(f"alpha topic word {index}" for index in range(4)),
        *(f"beta topic term {index}" for index in range(3)),
        *(f"gamma topic item {index}" for index in range(2)),
        "strong beta outlier",
        "medium beta outlier",
        "weak beta outlier",
        "generic near-mean outlier",
    ]
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, -1, -1, -1, -1])
    # Save as float64 to confirm preview and apply both match in float32 with identical counts
    embeddings = np.array(
        [
            *([[10.0, -0.25, 0.25, 0.0]] * 4),
            *([[10.0, 2.0, -0.125, 0.0]] * 3),
            *([[10.0, -1.75, -0.125, 0.0]] * 2),
            [10.0, 0.5, 0.0, 0.0],
            [10.0, 0.5, 0.0, 0.5],
            [10.0, 0.125, 0.0, 0.5],
            [10.0, 0.0, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    docs_path = tmp_path / "docs.jsonl"
    docs_path.write_text(
        "".join(json.dumps({"text": text}) + "\n" for text in docs),
        encoding="utf-8",
    )
    emb_path = tmp_path / "embeddings.npy"
    np.save(emb_path, embeddings)

    session_dir = tmp_path / ".bertopic"
    topic_model = session.fit_topic_model(docs, embeddings.astype(np.float32), labels, 2, None)
    save_model(topic_model, session_dir, None)
    session.write_session(
        session_dir,
        {
            "docs": str(docs_path.resolve()),
            "text_col": "text",
            "embedding_model": None,
            "embeddings": str(emb_path.resolve()),
            "nr_documents": len(docs),
        },
    )
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))

    preview = format_outlier_preview(topic_model, docs, embeddings, nr_samples=1)
    assert preview[0].startswith("Outlier best-match centered cosine p10/p25/p50/p75/p90:")
    thr_lines = [line for line in preview if line.startswith("  thr=")]
    # Pick the p50 preview line and verify apply reassigns the exact same count to topic 1 (not topic 0)
    match = re.match(r"  thr=([0-9.]+): reassign (\d+),", thr_lines[1])
    assert match is not None
    threshold, expected_count = float(match.group(1)), int(match.group(2))
    assert expected_count == 2 and 0.3 < threshold < 0.7

    assert _apply_plan(monkeypatch, {"outlier_threshold": threshold}) == 0
    out = capsys.readouterr().out
    assert f"reassigned {expected_count}, remain 2" in out
    assert _read_saved(session_dir)["predictions"][-4:] == [1, 1, -1, -1]

    # Deleting down to one non-outlier topic falls back to uncentered cosine in both preview and apply
    assert _apply_plan(monkeypatch, {"delete": [1, 2]}) == 0
    delete_out = capsys.readouterr().out
    assert "Outlier best-match cosine p10/p25/p50/p75/p90:" in delete_out
    assert "centered cosine" not in delete_out
    assert _apply_plan(monkeypatch, {"outlier_threshold": 0.95}) == 0
    assert "remain 0 (0.0%)" in capsys.readouterr().out
    assert set(_read_saved(session_dir)["predictions"]) == {0}


def test_show_outliers_appends_quantile_bands(tmp_path, monkeypatch, capsys):
    """show -1 appends p10-p90 outlier bands once when sampling, and skips loading embeddings otherwise."""
    angles = np.linspace(0.05, 1.4, 12)
    docs = [
        *(f"alpha topic word {index}" for index in range(4)),
        *(f"beta topic term {index}" for index in range(3)),
        *(f"gamma topic item {index}" for index in range(2)),
        *(f"outlier {index:02d} " + "detail " * 15 for index in range(12)),
    ]
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, *([-1] * 12)])
    embeddings = np.array(
        [
            *([[10.0, -0.25, 0.25, 0.0]] * 4),
            *([[10.0, 2.0, -0.125, 0.0]] * 3),
            *([[10.0, -1.75, -0.125, 0.0]] * 2),
            *([10.0, float(np.cos(angle)), 0.0, float(np.sin(angle))] for angle in angles),
        ],
        dtype=np.float32,
    )
    docs_path = tmp_path / "docs.jsonl"
    docs_path.write_text("".join(json.dumps({"text": text}) + "\n" for text in docs), encoding="utf-8")
    emb_path = tmp_path / "embeddings.npy"
    np.save(emb_path, embeddings)

    session_dir = tmp_path / ".bertopic"
    topic_model = session.fit_topic_model(docs, embeddings, labels, 2, None)
    save_model(topic_model, session_dir, None)
    session.write_session(
        session_dir,
        {
            "docs": str(docs_path.resolve()),
            "text_col": "text",
            "embedding_model": None,
            "embeddings": str(emb_path.resolve()),
            "nr_documents": len(docs),
        },
    )
    monkeypatch.setenv("BERTOPIC_SESSION", str(session_dir))

    mmap_flags: list[bool] = []
    read_calls = 0
    real_load_embs = session.load_embeddings
    real_read_session = session.read_session

    def spy_load_embs(config, nr_docs, *, mmap=False):
        mmap_flags.append(mmap)
        return real_load_embs(config, nr_docs, mmap=mmap)

    def spy_read_session(path):
        nonlocal read_calls
        read_calls += 1
        return real_read_session(path)

    monkeypatch.setattr(session, "load_embeddings", spy_load_embs)
    monkeypatch.setattr(session, "read_session", spy_read_session)

    # --sample 0 skips session.json and embeddings; non-outlier show skips embeddings
    assert main(["show", "-1", "--docs", "0", "--sample", "0"]) == 0
    out_nosample = capsys.readouterr().out
    assert "T-1 (n=12)" in out_nosample and "Outlier best-match" not in out_nosample
    assert read_calls == 0 and mmap_flags == []

    assert main(["show", "0", "--sample", "2"]) == 0
    assert "Outlier best-match" not in capsys.readouterr().out
    assert mmap_flags == []

    # show -1 with --sample > 0 loads embeddings via mmap and prints all 5 bands (p10 through p90)
    assert main(["show", "-1", "--sample", "2", "--max-chars", "35"]) == 0
    out = capsys.readouterr().out
    assert mmap_flags == [True]
    assert out.count("Outlier best-match centered cosine p10/p25/p50/p75/p90:") == 1
    thr_lines = [line for line in out.splitlines() if line.startswith("  thr=")]
    match_lines = [line for line in out.splitlines() if re.match(r"^    [0-9.]+ -> T\d+ ", line)]
    assert len(thr_lines) == 5 and len(match_lines) == 10
    assert all(len(line.split("): ", 1)[1]) == 35 for line in match_lines)

    # Repeating -1 still appends the outlier-band preview only once
    assert main(["show", "-1", "-1", "--sample", "2"]) == 0
    assert capsys.readouterr().out.count("Outlier best-match centered cosine") == 1

    # apply's post-edit preview stays on p25-p90 (4 bands) and shows 2 borderline samples per band
    assert _apply_plan(monkeypatch, {"delete": [2]}) == 0
    apply_out = capsys.readouterr().out
    apply_thr = [line for line in apply_out.splitlines() if line.startswith("  thr=")]
    apply_matches = [line for line in apply_out.splitlines() if re.match(r"^    [0-9.]+ -> T\d+ ", line)]
    assert len(apply_thr) == 4 and len(apply_matches) == 8

    # All-outlier models report no non-outlier topics without loading embeddings
    assert _apply_plan(monkeypatch, {"delete": [0, 1]}) == 0
    capsys.readouterr()
    mmap_flags.clear()
    assert main(["show", "-1", "--sample", "2"]) == 0
    all_out = capsys.readouterr().out
    assert "Outliers: 21 (no non-outlier topics to match against)." in all_out
    assert mmap_flags == []
