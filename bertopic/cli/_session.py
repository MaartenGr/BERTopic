"""Session storage, document loading, and caching for the BERTopic CLI.

Each CLI command runs in its own process, while `BERTopic` intentionally keeps
documents and document embeddings out of saved models. This module manages the
local session directory that bridges commands on disk.
"""

import csv
import json
from pathlib import Path
import shutil
import statistics
import sys
from typing import TYPE_CHECKING, Any
import uuid
import warnings

import numpy as np

if TYPE_CHECKING:
    from bertopic import BERTopic
    from bertopic.backend import BaseEmbedder

DEFAULT_UMAP_PARAMS = {
    "n_neighbors": 15,
    "n_components": 5,
    "min_dist": 0.0,
    "metric": "cosine",
    "random_state": 42,
    "low_memory": False,
}
SUPPORTED_DOC_SUFFIXES = {".jsonl", ".ndjson", ".csv", ".tsv", ".txt"}
REQUIRED_SESSION_KEYS = ("docs", "text_col", "embeddings")


def _file_fingerprint(path: Path) -> list[int]:
    """Return a JSON-safe `[size, mtime_ns]` fingerprint to detect in-place file edits.

    Arguments:
        path: Existing file to inspect.

    Returns:
        Two-element list of file size in bytes and modification time in nanoseconds.
    """
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def replace_directory(staging_dir: Path, target_dir: Path) -> None:
    """Replace `target_dir` with `staging_dir`, restoring the original on failure.

    Both paths must live on the same filesystem so `rename` is atomic. When
    `target_dir` already exists, it is moved aside to a unique sibling backup
    before `staging_dir` is moved into place, avoiding partial overwrites or
    stale files.

    Arguments:
        staging_dir: Completed temporary directory to move into `target_dir`.
        target_dir: Destination directory path to create or replace.
    """
    if not target_dir.exists() and not target_dir.is_symlink():
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir.rename(target_dir)
        return

    backup_dir = target_dir.parent / f".{target_dir.name}.old.{uuid.uuid4().hex[:8]}"
    target_dir.rename(backup_dir)
    try:
        staging_dir.rename(target_dir)
    except BaseException:
        backup_dir.rename(target_dir)
        raise

    if backup_dir.is_symlink() or backup_dir.is_file():
        backup_dir.unlink(missing_ok=True)
    else:
        shutil.rmtree(backup_dir, ignore_errors=True)


def load_column(path: Path, column: str, *, as_text: bool = True) -> list[Any]:
    """Read one column from a JSONL, CSV, TSV, or plain-text document file.

    Arguments:
        path: Path to the input file.
        column: Column or JSON key to read. Ignored for `.txt` files.
        as_text: Whether to convert values to strings, turning `None` into `""`.
                 Set to `False` to preserve raw IDs for `--id-col`.

    Returns:
        Non-empty list of values, one per row in the file.
    """
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_DOC_SUFFIXES:
        raise ValueError(f"Unsupported file format {suffix!r}. Use .jsonl, .ndjson, .csv, .tsv, or .txt.")
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    # Read plain text (one document per line), newline-delimited JSON, or delimited tables
    if suffix == ".txt":
        if not as_text:
            raise ValueError("--id-col is only supported for .jsonl, .ndjson, .csv, and .tsv files.")
        with path.open(encoding="utf-8") as file:
            values: list[Any] = [line.rstrip("\r\n") for line in file]
    elif suffix in {".jsonl", ".ndjson"}:
        values = []
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(
                        f"Line {line_number} of {path.name} must be a JSON object, got {type(row).__name__}."
                    )
                if column not in row:
                    raise ValueError(
                        f"Column {column!r} not found in {path.name}. Available keys: {sorted(row)}"
                    )
                values.append(row[column])
    else:
        # Raise the CSV field limit for long documents and restore it afterward
        previous_limit = csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
        delimiter = "\t" if suffix == ".tsv" else ","
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file, delimiter=delimiter)
                field_names = list(reader.fieldnames or ())
                if column not in field_names:
                    raise ValueError(
                        f"Column {column!r} not found in {path.name}. Available columns: {field_names}"
                    )
                values = [row[column] for row in reader]
        finally:
            csv.field_size_limit(previous_limit)

    if as_text:
        values = ["" if value is None else str(value) for value in values]
    if not values:
        raise ValueError(f"No documents found in {path}.")
    return values


def read_session(session_dir: Path) -> dict[str, Any]:
    """Read and validate `session.json` from `session_dir`.

    Arguments:
        session_dir: Directory containing `session.json`.

    Returns:
        Parsed session metadata dictionary containing the required pointer keys.
    """
    session_path = session_dir / "session.json"
    if not session_path.is_file():
        raise FileNotFoundError(f"No session found in {session_dir}. Run `bertopic prepare` first.")
    config = json.loads(session_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid session.json in {session_dir}: expected a JSON object.")
    missing = [
        key for key in REQUIRED_SESSION_KEYS if not isinstance(config.get(key), str) or not config[key]
    ]
    if missing:
        raise ValueError(f"Invalid session.json in {session_dir}: missing or invalid key(s) {missing}.")
    return config


def write_session(session_dir: Path, session_config: dict[str, Any]) -> None:
    """Write `session.json` atomically into `session_dir`.

    Arguments:
        session_dir: Session directory to write into.
        session_config: JSON-serializable session metadata dictionary.
    """
    session_dir.mkdir(parents=True, exist_ok=True)
    session_path = session_dir / "session.json"
    staging_path = session_dir / "session.json.tmp"
    staging_path.write_text(json.dumps(session_config, indent=2) + "\n", encoding="utf-8")
    staging_path.replace(session_path)


def load_documents(session_config: dict[str, Any], nr_documents: int) -> list[str]:
    """Load the session's documents and verify the row count matches the model.

    Arguments:
        session_config: Parsed `session.json` dictionary.
        nr_documents: Expected number of documents.

    Returns:
        List of document strings aligned with the fitted model.
    """
    docs = load_column(Path(session_config["docs"]), session_config["text_col"])
    if len(docs) != nr_documents:
        raise ValueError(f"Document count ({len(docs)}) does not match model ({nr_documents}).")
    return docs


def load_embeddings(session_config: dict[str, Any], nr_documents: int, *, mmap: bool = False) -> np.ndarray:
    """Load the session's 2-D document embeddings and verify the row count.

    Arguments:
        session_config: Parsed `session.json` dictionary.
        nr_documents: Expected number of rows in the embedding matrix.
        mmap: Whether to open the `.npy` file as a read-only memory map.

    Returns:
        A 2-D NumPy array (or memory map) of shape `(nr_documents, embedding_dim)`.
    """
    embeddings = np.load(session_config["embeddings"], mmap_mode="r" if mmap else None)
    if embeddings.ndim != 2 or embeddings.shape[0] != nr_documents:
        raise ValueError(f"Embeddings have shape {embeddings.shape}, expected {nr_documents} rows.")
    return embeddings


def load_embedding_model(embedding_model: str | None) -> "BaseEmbedder":
    """Load a text embedding backend, skipping media encoders for the default model.

    Arguments:
        embedding_model: Model identifier, or `None` for BERTopic's default text model.

    Returns:
        Initialized `BaseEmbedder` backend.
    """
    from bertopic.backend._utils import DEFAULT_EMBEDDING_MODEL, select_backend

    if embedding_model in (None, DEFAULT_EMBEDDING_MODEL):
        return select_backend(None)
    return select_backend(embedding_model)


def load_model(session_dir: Path, *, model_dir: Path | None = None) -> "BERTopic":
    """Load a saved safetensors model without loading embedding-model weights.

    Arguments:
        session_dir: Session directory containing `model/`.
        model_dir: Optional explicit model directory (used when verifying exports).

    Returns:
        Loaded `BERTopic` instance with a placeholder `BaseEmbedder`.
    """
    target_dir = model_dir if model_dir is not None else session_dir / "model"
    if not target_dir.is_dir():
        raise FileNotFoundError(f"No fitted model found in {session_dir}. Run `bertopic prepare` first.")

    from bertopic import BERTopic
    from bertopic.backend import BaseEmbedder

    return BERTopic.load(str(target_dir), embedding_model=BaseEmbedder())


def save_model(topic_model: "BERTopic", session_dir: Path, embedding_model: str | None) -> Path:
    """Save a safetensors model into a staging folder and swap it into `model/`.

    Arguments:
        topic_model: Fitted `BERTopic` model to persist.
        session_dir: Session directory containing `model/`.
        embedding_model: Optional embedding model name to record in `config.json`.

    Returns:
        Path to the saved `model/` directory.
    """
    session_dir.mkdir(parents=True, exist_ok=True)
    model_dir = session_dir / "model"
    staging_dir = session_dir / "model.tmp"
    shutil.rmtree(staging_dir, ignore_errors=True)
    try:
        topic_model.save(
            str(staging_dir),
            serialization="safetensors",
            save_ctfidf=True,
            save_embedding_model=embedding_model or False,
        )
        replace_directory(staging_dir, model_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return model_dir


def reduce_embeddings(embeddings: np.ndarray, umap_params: dict[str, Any]) -> np.ndarray:
    """Reduce `embeddings` with UMAP while silencing UMAP's layout and seed warnings.

    Arguments:
        embeddings: 2-D document embedding matrix.
        umap_params: Keyword arguments forwarded to `umap.UMAP`.

    Returns:
        2-D array of reduced document coordinates.
    """
    from umap import UMAP

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="umap")
        warnings.filterwarnings("ignore", category=UserWarning, module="umap")
        return UMAP(**umap_params).fit_transform(embeddings)


def cluster_embeddings(
    umap_embeddings: np.ndarray,
    min_cluster_size: int,
    min_samples: int | None,
    cluster_selection_method: str,
) -> np.ndarray:
    """Cluster reduced embeddings with HDBSCAN and return one label per row.

    Arguments:
        umap_embeddings: 2-D reduced embedding coordinates.
        min_cluster_size: Minimum number of documents in a cluster.
        min_samples: Optional HDBSCAN `min_samples` override.
        cluster_selection_method: Cluster selection strategy (`"eom"` or `"leaf"`).

    Returns:
        1-D array of integer cluster labels (`-1` for outliers).
    """
    from hdbscan import HDBSCAN

    return HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method=cluster_selection_method,
    ).fit_predict(umap_embeddings)


def fit_topic_model(
    docs: list[str],
    embeddings: np.ndarray,
    labels: np.ndarray,
    min_topic_size: int,
    stop_words: str | list[str] | None = None,
) -> "BERTopic":
    """Fit a BERTopic model on precomputed embeddings and cluster labels.

    Arguments:
        docs: Input document strings.
        embeddings: 2-D document embeddings aligned with `docs`.
        labels: 1-D cluster labels aligned with `docs`.
        min_topic_size: `min_topic_size` recorded on the fitted model.
        stop_words: Optional `CountVectorizer` stop-words setting.

    Returns:
        Fitted `BERTopic` model using placeholder reducer, clusterer, and embedder.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    from bertopic import BERTopic
    from bertopic.backend import BaseEmbedder
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    topic_model = BERTopic(
        embedding_model=BaseEmbedder(),
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=BaseCluster(),
        vectorizer_model=CountVectorizer(stop_words=stop_words),
        min_topic_size=min_topic_size,
        calculate_probabilities=False,
    )
    topic_model.fit_transform(docs, embeddings=embeddings, y=labels)
    return topic_model


def default_sweep_sizes(nr_documents: int) -> list[int]:
    """Return up to four `min_cluster_size` candidates scaled to the corpus size.

    Arguments:
        nr_documents: Number of documents in the corpus.

    Returns:
        Sorted list of distinct `min_cluster_size` integers (each at least 5).
    """
    base_size = max(5, round(nr_documents / 2000 / 5) * 5)
    max_size = max(5, nr_documents // 10)
    return sorted({min(base_size * factor, max_size) for factor in (1, 2, 4, 8)})


def _resolve_embeddings(
    session_dir: Path,
    existing_config: dict[str, Any],
    docs: list[str],
    *,
    embeddings_arg: str | None,
    model: str | None,
    docs_changed: bool,
    same_docs_path: bool,
) -> tuple[Path, list[int], np.ndarray, str | None, bool]:
    """Load, reuse, or compute document embeddings and report whether they changed.

    External `.npy` files are referenced in place rather than copied.

    Arguments:
        session_dir: Session directory storing cached `embeddings.npy`.
        existing_config: Previously saved `session.json` contents, or `{}`.
        docs: Loaded document strings.
        embeddings_arg: Optional explicit path to a precomputed `.npy` file.
        model: Optional embedding model identifier passed by the caller.
        docs_changed: Whether the document path, column, or fingerprint changed.
        same_docs_path: Whether `docs` resolves to the same path as the prior session.

    Returns:
        Tuple of `(embeddings_path, embeddings_stat, embeddings, model_name, changed)`.
    """
    session_embeddings_path = (session_dir / "embeddings.npy").resolve()
    cached_raw = existing_config.get("embeddings")
    cached_path = Path(cached_raw) if isinstance(cached_raw, str) and cached_raw else None
    model_changed = model is not None and model != existing_config.get("embedding_model")
    reuse_cached = (
        not docs_changed
        and cached_path is not None
        and cached_path.is_file()
        and not (cached_path.resolve() == session_embeddings_path and model_changed)
    )

    if embeddings_arg is not None or reuse_cached:
        embeddings_path = Path(embeddings_arg).resolve() if embeddings_arg is not None else cached_path
        embeddings_stat = _file_fingerprint(embeddings_path)
        embeddings = np.load(embeddings_path)
        stat_changed = (
            "embeddings_stat" in existing_config and existing_config["embeddings_stat"] != embeddings_stat
        )
        changed = docs_changed or existing_config.get("embeddings") != str(embeddings_path) or stat_changed
        previous_model = None if changed else existing_config.get("embedding_model")
        model_name = model if model is not None else previous_model
    else:
        # Keep the prior model when re-embedding the same file after an in-place edit
        requested_model = (
            model
            if model is not None
            else (existing_config.get("embedding_model") if same_docs_path else None)
        )
        backend = load_embedding_model(requested_model)
        model_name = getattr(backend, "_hf_model", None)
        print(f"Embedding {len(docs):,} docs with {model_name or 'default model'}...", flush=True)
        embeddings = np.asarray(backend.embed_documents(docs, verbose=True), dtype=np.float32)
        session_dir.mkdir(parents=True, exist_ok=True)
        embeddings_path = session_embeddings_path
        np.save(embeddings_path, embeddings)
        embeddings_stat = _file_fingerprint(embeddings_path)
        changed = True

    if embeddings.ndim != 2 or embeddings.shape[0] != len(docs):
        raise ValueError(f"Embeddings have shape {embeddings.shape}, expected {len(docs)} rows.")
    return embeddings_path, embeddings_stat, embeddings, model_name, changed


def prepare_session(
    session_dir: Path,
    *,
    docs_arg: str | None = None,
    text_col: str | None = None,
    model: str | None = None,
    embeddings_arg: str | None = None,
    seed: int | None = None,
    stop_words: str | list[str] | None = None,
    stop_words_set: bool = False,
) -> tuple[dict[str, Any], list[str], np.ndarray, np.ndarray]:
    """Load documents, reuse or compute embeddings and UMAP coordinates, and save `session.json`.

    Steps:
        1. Read any existing `session.json`, load documents, and print corpus counts.
        2. Load, reuse, or compute document embeddings (invalidating on in-place edits).
        3. Reuse or compute cached UMAP coordinates.
        4. Resolve persisted stop words and write `session.json` atomically.

    Arguments:
        session_dir: Directory storing `session.json` and cached arrays.
        docs_arg: Optional path to the documents file (required for a new session).
        text_col: Optional text column name for tabular inputs (defaults to `"text"`).
        model: Optional embedding model identifier.
        embeddings_arg: Optional path to precomputed `.npy` document embeddings.
        seed: Optional UMAP `random_state` override (defaults to 42).
        stop_words: Parsed stop-words value when `stop_words_set` is `True`.
        stop_words_set: Whether the caller explicitly passed `--stop-words`.

    Returns:
        Tuple of `(session_config, docs, embeddings, umap_embeddings)`.
    """
    # 1. Read prior session metadata, load documents, and print basic corpus statistics
    session_path = session_dir / "session.json"
    existing_config: dict[str, Any] = {}
    if session_path.is_file():
        loaded = json.loads(session_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Invalid session.json in {session_dir}: expected a JSON object.")
        existing_config = loaded
    if docs_arg is None:
        if not existing_config:
            raise FileNotFoundError(
                f"No session in {session_dir}. Pass a documents file to `bertopic prepare`."
            )
        if not isinstance(existing_config.get("docs"), str) or not existing_config["docs"]:
            raise ValueError(f"Invalid session.json in {session_dir}: missing or invalid 'docs' key.")

    docs_path = Path(docs_arg).resolve() if docs_arg is not None else Path(existing_config["docs"])
    resolved_text_col = text_col if text_col is not None else existing_config.get("text_col", "text")
    if not isinstance(resolved_text_col, str) or not resolved_text_col:
        raise ValueError("`text_col` must be a non-empty string.")
    docs = load_column(docs_path, resolved_text_col)
    docs_stat = _file_fingerprint(docs_path)
    same_docs_path = existing_config.get("docs") == str(docs_path)
    docs_stat_changed = "docs_stat" in existing_config and existing_config["docs_stat"] != docs_stat
    docs_changed = (
        not same_docs_path or existing_config.get("text_col") != resolved_text_col or docs_stat_changed
    )

    doc_lengths = [len(doc) for doc in docs]
    nr_empty = sum(not doc.strip() for doc in docs)
    nr_duplicates = len(docs) - len(set(docs))
    print(
        f"Loaded {len(docs):,} docs ({nr_empty:,} empty, {nr_duplicates:,} exact duplicates, "
        f"median {int(statistics.median(doc_lengths)):,} chars, max {max(doc_lengths):,} chars)",
        flush=True,
    )

    # 2. Load, reuse, or compute document embeddings
    embeddings_path, embeddings_stat, embeddings, model_name, embeddings_changed = _resolve_embeddings(
        session_dir,
        existing_config,
        docs,
        embeddings_arg=embeddings_arg,
        model=model,
        docs_changed=docs_changed,
        same_docs_path=same_docs_path,
    )

    # 3. Reuse or compute reduced UMAP embeddings
    session_dir.mkdir(parents=True, exist_ok=True)
    saved_umap_params = {} if docs_changed else existing_config.get("umap", {})
    if not isinstance(saved_umap_params, dict):
        saved_umap_params = {}
    umap_params = {**DEFAULT_UMAP_PARAMS, **saved_umap_params}
    if seed is not None:
        umap_params["random_state"] = seed

    reduced_path = session_dir / "reduced.npy"
    if not embeddings_changed and reduced_path.is_file() and existing_config.get("umap") == umap_params:
        umap_embeddings = np.load(reduced_path)
    else:
        umap_embeddings = reduce_embeddings(embeddings, umap_params)
        np.save(reduced_path, umap_embeddings)

    # 4. Keep stop words across refits of the same corpus, and save updated session metadata
    if stop_words_set:
        resolved_stop_words = stop_words
    elif not docs_changed:
        resolved_stop_words = existing_config.get("stop_words")
    else:
        resolved_stop_words = None

    session_config = {
        "docs": str(docs_path),
        "docs_stat": docs_stat,
        "text_col": resolved_text_col,
        "embedding_model": model_name,
        "embeddings": str(embeddings_path),
        "embeddings_stat": embeddings_stat,
        "nr_documents": len(docs),
        "stop_words": resolved_stop_words,
        "umap": umap_params,
    }
    write_session(session_dir, session_config)
    return session_config, docs, embeddings, umap_embeddings
