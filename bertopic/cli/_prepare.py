"""The `bertopic prepare` command: caching, HDBSCAN sweep, fitting, and digest output."""

import argparse
from collections.abc import Callable
from pathlib import Path
import random
import statistics
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

from bertopic.cli import _diagnostics as diagnostics
from bertopic.cli import _format as fmt
from bertopic.cli import _session as session

if TYPE_CHECKING:
    from bertopic import BERTopic
    from bertopic._topics import Topics

SHORT_DOC_MEDIAN_CHARS = 160
SHORT_DOC_MAX_TOPICS = 120
SHORT_DOC_EXCERPTS = 3
SHORT_DOC_EXCERPT_CHARS = 70
TOP_PAIRS = 12
TOP_SPREAD = 10
TOP_LARGE_EXTRA = 5


def _largest_cluster_words(
    doc_bow: Any,
    vocab: np.ndarray | None,
    labels: np.ndarray,
    nr_words: int = 4,
) -> str:
    """Return top c-TF-IDF words for the largest non-outlier cluster in a sweep row.

    Arguments:
        doc_bow: Sparse document-term count matrix, or `None` when the vocabulary is empty.
        vocab: Feature names matching the columns of `doc_bow`, or `None`.
        labels: 1-D cluster label array aligned with the rows of `doc_bow`.
        nr_words: Maximum number of words to return.

    Returns:
        Comma-separated distinctive words, or `"-"` when no words can be scored.
    """
    if doc_bow is None or vocab is None:
        return "-"

    unique_labels, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    non_outlier_rows = np.flatnonzero(unique_labels != -1)
    if len(non_outlier_rows) == 0:
        return "-"
    largest_row = int(non_outlier_rows[int(np.argmax(counts[non_outlier_rows]))])

    # Aggregate document counts across every cluster (including -1 so every column has df >= 1)
    indicator = sp.csr_matrix(
        (np.ones(len(labels), dtype=np.float64), (inverse, np.arange(len(labels)))),
        shape=(len(unique_labels), len(labels)),
    )
    class_bow = indicator @ doc_bow
    if class_bow[largest_row].nnz == 0:
        return "-"

    from bertopic.vectorizers import ClassTfidfTransformer

    transformer = ClassTfidfTransformer().fit(class_bow)
    scores = transformer.transform(class_bow[largest_row]).toarray().ravel()
    top_indices = np.argsort(scores)[::-1][:nr_words]
    return ", ".join(str(vocab[index]) for index in top_indices if scores[index] > 0) or "-"


def _run_sweep(
    docs: list[str],
    umap_embeddings: np.ndarray,
    stop_words: str | list[str] | None,
    cluster_sizes: list[int],
    min_samples: int | None,
    selection_methods: list[str],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Compare HDBSCAN settings on cached UMAP coordinates and format a compact table.

    Arguments:
        docs: Input document strings used to preview each largest cluster's words.
        umap_embeddings: Cached 2-D reduced embeddings.
        stop_words: Optional `CountVectorizer` stop-words setting.
        cluster_sizes: Candidate `min_cluster_size` values to evaluate.
        min_samples: Optional HDBSCAN `min_samples` override applied to every row.
        selection_methods: Cluster selection methods to evaluate (`"eom"`, `"leaf"`).

    Returns:
        Tuple of `(table_lines, rows)` where each row keeps its `labels` array so
        `prepare` can fit the chosen setting without clustering a second time.
    """
    from sklearn.feature_extraction.text import CountVectorizer

    # Build one capped bag-of-words matrix so every sweep row can name its largest cluster
    doc_bow: Any = None
    vocab: np.ndarray | None = None
    try:
        vectorizer = CountVectorizer(stop_words=stop_words, max_features=5000)
        doc_bow = vectorizer.fit_transform(docs)
        vocab = vectorizer.get_feature_names_out()
    except ValueError as error:
        if "empty vocabulary" not in str(error).lower():
            raise

    samples_header = f"{'samples':>7}  " if min_samples is not None else ""
    samples_cell = f"{min_samples:>7}  " if min_samples is not None else ""
    lines = [
        f"{'size':>5}  {samples_header}{'method':<6}  {'topics':>6}  "
        f"{'outliers':>14}  {'min/med/max':>13}  largest_cluster_words"
    ]
    rows: list[dict[str, Any]] = []
    for method in selection_methods:
        for size in cluster_sizes:
            labels = session.cluster_embeddings(umap_embeddings, size, min_samples, method)
            nr_outliers = int(np.sum(labels == -1))
            _, counts = np.unique(labels[labels != -1], return_counts=True)
            nr_topics = len(counts)
            size_text = f"{counts.min()}/{int(np.median(counts))}/{counts.max()}" if nr_topics else "0/0/0"
            outlier_text = f"{nr_outliers:,} ({nr_outliers / len(labels):.1%})"
            top_words = _largest_cluster_words(doc_bow, vocab, labels)
            lines.append(
                f"{size:>5}  {samples_cell}{method:<6}  {nr_topics:>6}  "
                f"{outlier_text:>14}  {size_text:>13}  {top_words}"
            )
            rows.append({"size": size, "method": method, "topics": nr_topics, "labels": labels})
    return lines, rows


def _pick_default_row(
    rows: list[dict[str, Any]],
    cluster_sizes: list[int],
    selection_methods: list[str],
) -> dict[str, Any]:
    """Choose a default sweep row, preferring the second candidate size with at least 3 topics.

    Arguments:
        rows: Sweep result dictionaries returned by `_run_sweep`.
        cluster_sizes: Candidate `min_cluster_size` values in sweep order.
        selection_methods: Selection methods in preference order.

    Returns:
        The selected sweep row dictionary.
    """
    preferred_size = cluster_sizes[1] if len(cluster_sizes) >= 2 else cluster_sizes[0]
    ordered_sizes = [preferred_size, *(size for size in cluster_sizes if size != preferred_size)]
    by_key = {(row["size"], row["method"]): row for row in rows}
    for method in selection_methods:
        for size in ordered_sizes:
            candidate = by_key.get((size, method))
            if candidate is not None and candidate["topics"] >= 3:
                return candidate
    return rows[0]


def _format_topic_section(
    topics: "Topics",
    docs: list[str],
    mean_similarities: dict[int, float],
    rows_by_topic: dict[int, list[int]],
    *,
    use_short_excerpts: bool,
) -> tuple[list[str], dict[int, set[str]]]:
    """Format one compact digest line per topic and record shown excerpts.

    Arguments:
        topics: Fitted topic collection.
        docs: Input document strings.
        mean_similarities: Mean document-to-centroid cosine similarity per topic ID.
        rows_by_topic: Member row indices grouped by topic ID (populated for short-text corpora).
        use_short_excerpts: Whether to include up to three short excerpts per topic.

    Returns:
        Tuple of `(section_lines, seen_by_topic)` for avoiding repeated samples downstream.
    """
    excerpt_count = SHORT_DOC_EXCERPTS if use_short_excerpts else 1
    excerpt_chars = SHORT_DOC_EXCERPT_CHARS if use_short_excerpts else fmt.EXCERPT_CHARS
    lines = ["", "## Topics (id | n | mean_sim | keywords | excerpts)"]
    outlier_topic = topics.get(-1)
    if outlier_topic is not None:
        outlier_words = ", ".join(fmt.get_representation_words(outlier_topic, "Main", 6))
        lines.append(f"T-1 | n={outlier_topic.nr_documents} | - | {outlier_words}")

    seen_by_topic: dict[int, set[str]] = {}
    for topic_id in topics.topic_ids(outliers=False):
        topic = topics[topic_id]
        seen: set[str] = set()
        candidates = list(topic.representative_documents)
        if use_short_excerpts:
            members = rows_by_topic.get(topic_id, [])
            sampled = random.Random(42 + topic_id).sample(members, min(len(members), excerpt_count + 3))
            candidates.extend(docs[row_index] for row_index in sampled)
        excerpts = fmt.pick_distinct_excerpts(candidates, excerpt_count, excerpt_chars, seen)
        seen_by_topic[topic_id] = seen

        sim_text = f"{mean_similarities[topic_id]:.3f}" if topic_id in mean_similarities else "-"
        label = topic.custom_label or topic.zeroshot_label
        label_text = f" [{label}]" if label else ""
        words = ", ".join(fmt.get_representation_words(topic, "Main", 6))
        lines.append(
            f"T{topic_id}{label_text} | n={topic.nr_documents} | {sim_text} | {words} | "
            f"{' ; '.join(excerpts)}"
        )
    return lines, seen_by_topic


def _format_flagged_sections(
    topics: "Topics",
    report: dict[str, Any],
    pairs: list[dict[str, Any]],
    spread: list[dict[str, Any]],
    large_extra: list[int],
    sample_unseen: Callable[[int, int], list[str]],
) -> list[str]:
    """Format the closest-pairs and spread-out/large-topics digest sections.

    Arguments:
        topics: Fitted topic collection.
        report: Dictionary returned by `diagnostics.diagnose_topics`.
        pairs: Top closest topic pairs to display.
        spread: Most spread-out topics to display.
        large_extra: Additional notably large topic IDs not already in `spread`.
        sample_unseen: Callback returning unseen truncated excerpts for `(topic_id, count)`.

    Returns:
        Markdown lines for both inspection sections.
    """
    nr_topics = report["overview"]["nr_topics"]
    pair_median = report["pair_similarity_median"]
    pair_metric = "centered cosine" if nr_topics >= 3 else "cosine"
    pair_note = f"{pair_metric}, median {pair_median:.3f}, " if pair_median is not None else ""
    lines = ["", f"## Closest pairs ({pair_note}merge only if same subject)"]
    for pair in pairs:
        first_id, second_id = pair["first_topic"], pair["second_topic"]
        first_words = fmt.get_representation_words(topics[first_id], "Main", 10)
        second_words = fmt.get_representation_words(topics[second_id], "Main", 10)
        only_first = [word for word in first_words if word not in set(second_words)][:4] or first_words[:3]
        only_second = [word for word in second_words if word not in set(first_words)][:4] or second_words[:3]
        first_sample = sample_unseen(first_id, 1)
        second_sample = sample_unseen(second_id, 1)
        lines.append(
            f"{pair['similarity']:.3f}  T{first_id} (n={topics[first_id].nr_documents}) "
            f"<-> T{second_id} (n={topics[second_id].nr_documents})"
        )
        lines.append(
            f"  T{first_id} only: {', '.join(only_first)} | {first_sample[0] if first_sample else ''}"
        )
        lines.append(
            f"  T{second_id} only: {', '.join(only_second)} | {second_sample[0] if second_sample else ''}"
        )

    mean_similarities = report["mean_similarities"]
    mean_median = report["mean_similarity_median"]
    mean_metric = "centered cosine" if nr_topics >= 2 else "cosine"
    mean_note = f"{mean_metric}, median {mean_median:.3f}, " if mean_median is not None else ""
    lines.extend(["", f"## Spread-out and large topics ({mean_note}split only if mixing distinct subjects)"])
    large_set = set(large_extra)
    for topic_id in [*(item["id"] for item in spread), *large_extra]:
        tag = "large" if topic_id in large_set else "spread"
        sim_text = f"{mean_similarities[topic_id]:.3f}" if topic_id in mean_similarities else "-"
        words = ", ".join(fmt.get_representation_words(topics[topic_id], "Main", 6))
        lines.append(f"T{topic_id} ({tag}, n={topics[topic_id].nr_documents}, sim={sim_text}): {words}")
        for sample in sample_unseen(topic_id, 3):
            lines.append(f"  - {sample}")
    return lines


def _build_digest(
    topic_model: "BERTopic",
    docs: list[str],
    embeddings: np.ndarray,
    fit_note: str,
    sweep_lines: list[str] | None,
) -> str:
    """Build one compact Markdown digest of the fitted model, flagged topics, and outlier quantiles.

    Arguments:
        topic_model: Fitted `BERTopic` model.
        docs: Input document strings aligned with `topic_model.topics.predictions`.
        embeddings: 2-D document embeddings aligned with `docs`.
        fit_note: Short summary of the fitted HDBSCAN settings for the heading.
        sweep_lines: Optional formatted sweep table lines.

    Returns:
        Complete Markdown digest ending with a newline.
    """
    topics = topic_model.topics
    topic_ids = topics.topic_ids(outliers=False)
    report = diagnostics.diagnose_topics(topics, embeddings, top=max(TOP_PAIRS, TOP_SPREAD))

    lines = [f"# BERTopic Digest ({fit_note})", fmt.format_overview(report["overview"])]
    if sweep_lines:
        lines.extend(
            [
                "",
                "## Sweep (re-run `prepare` with --min-cluster-size/--min-samples/--selection to switch)",
                *sweep_lines,
            ]
        )

    # Identify topics needing extra random samples so predictions are scanned once
    pairs = report["most_similar_pairs"][:TOP_PAIRS]
    spread = report["lowest_similarity"][:TOP_SPREAD]
    spread_ids = {item["id"] for item in spread}
    median_size = report["overview"]["size_median"]
    large_extra = [
        topic_id
        for topic_id in sorted(topic_ids, key=lambda item: -topics[item].nr_documents)
        if topic_id not in spread_ids and topics[topic_id].nr_documents >= max(40, 2 * median_size)
    ][:TOP_LARGE_EXTRA]

    median_doc_chars = statistics.median(len(doc) for doc in docs) if docs else 0
    use_short_excerpts = median_doc_chars <= SHORT_DOC_MEDIAN_CHARS and len(topic_ids) <= SHORT_DOC_MAX_TOPICS
    needed_ids = set(topic_ids) if use_short_excerpts else (set(spread_ids) | set(large_extra))
    for pair in pairs:
        needed_ids.add(pair["first_topic"])
        needed_ids.add(pair["second_topic"])
    rows_by_topic = fmt.group_rows_by_topic(topics.predictions, needed_ids)

    # 1. Compact per-topic table
    topic_lines, seen_by_topic = _format_topic_section(
        topics, docs, report["mean_similarities"], rows_by_topic, use_short_excerpts=use_short_excerpts
    )
    lines.extend(topic_lines)

    def sample_unseen(topic_id: int, count: int) -> list[str]:
        members = rows_by_topic.get(topic_id, [])
        if not members:
            return []
        pool_size = min(len(members), count + len(seen_by_topic.get(topic_id, ())) + 3)
        pool = random.Random(100 + topic_id).sample(members, pool_size)
        seen = set(seen_by_topic.get(topic_id, ()))
        return fmt.pick_distinct_excerpts(
            (docs[row_index] for row_index in pool), count, fmt.EXCERPT_CHARS, seen
        )

    # 2. Closest pairs and spread-out or large topics
    lines.extend(_format_flagged_sections(topics, report, pairs, spread, large_extra, sample_unseen))

    # 3. Outlier cosine quantile preview
    lines.extend(
        [
            "",
            "## Outliers (preview of lowest-scoring matches per quantile)",
            *fmt.format_outlier_preview(topic_model, docs, embeddings, nr_samples=2),
        ]
    )
    return "\n".join(lines) + "\n"


def prepare(session_dir: Path, args: argparse.Namespace) -> None:
    """Cache embeddings and UMAP, optionally sweep HDBSCAN, fit a model, and emit a digest.

    Steps:
        1. Validate clustering and sweep options before loading or writing session state.
        2. Load documents and reuse or compute embeddings and UMAP coordinates.
        3. Sweep HDBSCAN sizes (unless `--min-cluster-size` is set alone) and fit.
        4. Save the model, clear stale spilled output files, and print or save `digest.md`.

    Arguments:
        session_dir: Session directory storing cached arrays, `session.json`, and `model/`.
        args: Parsed `prepare` subcommand arguments.
    """
    # 1. Validate options before touching the session directory
    if args.min_cluster_size is not None and args.min_cluster_size < 2:
        raise ValueError("--min-cluster-size must be at least 2.")
    if args.min_samples is not None and args.min_samples < 1:
        raise ValueError("--min-samples must be at least 1.")
    sweep_sizes = (
        list(dict.fromkeys(fmt.parse_int_list(args.sweep_sizes, "--sweep-sizes")))
        if args.sweep_sizes is not None
        else None
    )
    if sweep_sizes is not None and any(size < 2 for size in sweep_sizes):
        raise ValueError("--sweep-sizes values must be at least 2.")
    parsed_stop_words = fmt.parse_stop_words(args.stop_words)

    # 2. Load documents and reuse or compute embeddings and UMAP coordinates
    session_config, docs, embeddings, umap_embeddings = session.prepare_session(
        session_dir,
        docs_arg=args.docs,
        text_col=args.text_col,
        model=args.model,
        embeddings_arg=args.embeddings,
        seed=args.seed,
        stop_words=parsed_stop_words,
        stop_words_set=args.stop_words is not None,
    )
    stop_words = session_config["stop_words"]

    # 3. Sweep HDBSCAN settings when needed and fit the selected clustering
    min_samples = args.min_samples
    selection_methods = [args.selection] if args.selection is not None else ["eom", "leaf"]
    run_sweep = args.min_cluster_size is None or sweep_sizes is not None
    sweep_lines: list[str] | None = None
    sweep_rows: list[dict[str, Any]] = []
    candidate_sizes = sweep_sizes if sweep_sizes is not None else session.default_sweep_sizes(len(docs))
    if run_sweep:
        sweep_lines, sweep_rows = _run_sweep(
            docs, umap_embeddings, stop_words, candidate_sizes, min_samples, selection_methods
        )

    if args.min_cluster_size is not None:
        min_cluster_size = args.min_cluster_size
        selection = args.selection or "eom"
        # Reuse matching sweep labels when `--sweep-sizes` already ran this exact configuration
        matched = next(
            (
                row["labels"]
                for row in sweep_rows
                if row["size"] == min_cluster_size and row["method"] == selection
            ),
            None,
        )
        labels = (
            matched
            if matched is not None
            else session.cluster_embeddings(umap_embeddings, min_cluster_size, min_samples, selection)
        )
    else:
        chosen = _pick_default_row(sweep_rows, candidate_sizes, selection_methods)
        min_cluster_size = chosen["size"]
        selection = chosen["method"]
        labels = chosen["labels"]

    topic_model = session.fit_topic_model(docs, embeddings, labels, min_cluster_size, stop_words)

    # 4. Save the model, clear stale spilled outputs, and emit the digest
    session.save_model(topic_model, session_dir, session_config["embedding_model"])
    (session_dir / "last_apply.md").unlink(missing_ok=True)
    for stale_show in session_dir.glob("show_*.md"):
        stale_show.unlink(missing_ok=True)

    fit_note = f"min_cluster_size={min_cluster_size}, min_samples={min_samples}, selection={selection}"
    digest = _build_digest(topic_model, docs, embeddings, fit_note, sweep_lines)
    header_lines = digest.splitlines()[:2]
    if sweep_lines:
        header_lines = [*header_lines, "", "## Sweep", *sweep_lines]
    fmt.emit_or_save(digest, session_dir / "digest.md", header_lines, always_write=True)

    if session_config["embedding_model"] is None:
        print("Note: pass --model <name> to record which model produced --embeddings.", file=sys.stderr)
