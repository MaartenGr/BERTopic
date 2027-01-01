"""Shared parsing, text formatting, and output-spilling helpers for the BERTopic CLI."""

from collections import defaultdict
from collections.abc import Iterable
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from bertopic.cli import _diagnostics as diagnostics

if TYPE_CHECKING:
    from bertopic import BERTopic
    from bertopic._topics import Topic, Topics

INLINE_LIMIT_BYTES = 8500
EXCERPT_CHARS = 90


def parse_int_list(value: str, option_name: str) -> list[int]:
    """Parse a non-empty comma-separated string of integers.

    Arguments:
        value: Raw comma-separated option string.
        option_name: Flag name used in error messages.

    Returns:
        Non-empty list of parsed integers.
    """
    try:
        values = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as error:
        raise ValueError(f"{option_name} must be comma-separated integers, got {value!r}.") from error
    if not values:
        raise ValueError(f"{option_name} cannot be empty.")
    return values


def parse_word_list(value: str) -> list[str]:
    """Parse a comma-separated string of words, stripping whitespace and blanks.

    Arguments:
        value: Raw comma-separated word string.

    Returns:
        List of non-empty stripped words.
    """
    return [word.strip() for word in value.split(",") if word.strip()]


def parse_stop_words(value: str | None) -> str | list[str] | None:
    """Parse a stop-words option (`none`, `english`, or a comma-separated list).

    Arguments:
        value: Raw stop-words string, or `None`.

    Returns:
        `None` for no stop words, `"english"`, or a non-empty list of words.
    """
    if value is None or value.strip().lower() == "none":
        return None
    if value.strip().lower() == "english":
        return "english"
    return parse_word_list(value) or None


def normalize_text(text: str) -> str:
    """Collapse runs of whitespace in `text` into single spaces.

    Arguments:
        text: Input string.

    Returns:
        Single-line string with collapsed whitespace.
    """
    return " ".join(text.split())


def truncate_text(text: str, max_chars: int = EXCERPT_CHARS) -> str:
    """Collapse whitespace in `text` and truncate it to at most `max_chars` characters.

    Arguments:
        text: Input string.
        max_chars: Maximum output length (clamped at 0).

    Returns:
        Normalized and truncated string.
    """
    return normalize_text(text)[: max(max_chars, 0)]


def get_representation_words(topic: "Topic", aspect: str, nr_words: int) -> list[str]:
    """Return up to `nr_words` non-empty words from a topic's named representation aspect.

    Arguments:
        topic: Topic to read from.
        aspect: Representation aspect name, such as `"Main"`.
        nr_words: Maximum number of words to return.

    Returns:
        List of non-empty words, or `[]` when the aspect is absent.
    """
    representation = topic.representations.get(aspect)
    if representation is None:
        return []
    return [word for word in representation.words if word][: max(nr_words, 0)]


def format_representation(topic: "Topic", aspect: str, nr_words: int) -> str:
    """Format a topic representation aspect, preserving keys for `StructuredJSON`.

    Arguments:
        topic: Topic to read from.
        aspect: Representation aspect name.
        nr_words: Maximum number of words for word-based representations.

    Returns:
        Compact single-line string, or `""` when the aspect is absent.
    """
    from bertopic._topics import StructuredJSON

    representation = topic.representations.get(aspect)
    if representation is None:
        return ""
    if isinstance(representation, StructuredJSON):
        return json.dumps(representation.data, ensure_ascii=False, separators=(", ", ": "))
    return ", ".join(get_representation_words(topic, aspect, nr_words))


def count_outliers(topics: "Topics") -> int:
    """Return the number of documents assigned to the outlier topic (`-1`).

    Arguments:
        topics: Fitted topic collection.

    Returns:
        Outlier document count, or `0` when topic `-1` is absent.
    """
    outlier_topic = topics.get(-1)
    return outlier_topic.nr_documents if outlier_topic is not None else 0


def group_rows_by_topic(predictions: list[int], topic_ids: Iterable[int]) -> dict[int, list[int]]:
    """Group document row indices by topic ID for the requested `topic_ids` in one pass.

    Arguments:
        predictions: Topic ID assigned to each document row.
        topic_ids: Topic IDs whose member row indices should be collected.

    Returns:
        Mapping from topic ID to ascending list of member row indices.
    """
    requested_ids = set(topic_ids)
    rows_by_topic: dict[int, list[int]] = defaultdict(list)
    for row_index, topic_id in enumerate(predictions):
        if topic_id in requested_ids:
            rows_by_topic[topic_id].append(row_index)
    return rows_by_topic


def format_overview(overview: dict[str, Any]) -> str:
    """Format the one-line corpus and topic count summary.

    Arguments:
        overview: The `overview` dictionary returned by `diagnose_topics`.

    Returns:
        Single-line summary string.
    """
    return (
        f"Docs: {overview['nr_documents']:,} | Topics: {overview['nr_topics']} | "
        f"Outliers: {overview['nr_outliers']:,} ({overview['outlier_pct']:.1f}%) | "
        f"Size min/med/max: {overview['size_min']}/{overview['size_median']:.0f}/{overview['size_max']} | "
        f"Unlabeled: {overview['unlabeled']} | Inversions: {overview['size_inversions']}"
    )


def pick_distinct_excerpts(
    candidates: Iterable[str],
    count: int,
    max_chars: int,
    seen_full: set[str],
) -> list[str]:
    """Select up to `count` non-empty, distinct excerpts and record their normalized text.

    Arguments:
        candidates: Candidate document strings in preference order.
        count: Maximum number of excerpts to select.
        max_chars: Maximum character length of each returned excerpt.
        seen_full: Set of normalized full texts already shown; updated in place.

    Returns:
        List of distinct truncated excerpts.
    """
    if count <= 0:
        return []
    picked: list[str] = []
    seen_short: set[str] = set()
    for text in candidates:
        normalized = normalize_text(text)
        short = normalized[:max_chars]
        if not short or normalized in seen_full or short in seen_short:
            continue
        seen_full.add(normalized)
        seen_short.add(short)
        picked.append(short)
        if len(picked) >= count:
            break
    return picked


def format_outlier_preview(
    topic_model: "BERTopic",
    docs: list[str],
    embeddings: np.ndarray,
    *,
    nr_samples: int = 2,
    max_chars: int = EXCERPT_CHARS,
    include_p10: bool = False,
) -> list[str]:
    """Format outlier cosine quantiles and borderline matches per quantile threshold.

    Uses centered cosine similarity when at least two non-outlier topics exist,
    and uncentered cosine similarity when only one exists. Shows `p25`, `p50`,
    `p75`, and `p90` thresholds by default, or also `p10` when `include_p10=True`.

    Arguments:
        topic_model: Fitted `BERTopic` model.
        docs: Document strings aligned with `topic_model.topics.predictions`.
        embeddings: 2-D document embeddings (or memory map) aligned with `docs`.
        nr_samples: Number of lowest-scoring borderline matches to show per threshold.
        max_chars: Maximum character length of each sample excerpt.
        include_p10: Whether to include the `p10` threshold band in addition to `p25` through `p90`.

    Returns:
        Lines summarizing outlier similarity quantiles and sample matches.
    """
    from bertopic.variations._outliers import match_outlier_embeddings

    predictions = topic_model.topics.predictions
    outlier_rows = [index for index, topic_id in enumerate(predictions) if topic_id == -1]
    if not outlier_rows:
        return ["Outliers: 0 (nothing to reassign)."]
    topic_ids = topic_model.topics.topic_ids(outliers=False)
    if not topic_ids:
        return [f"Outliers: {len(outlier_rows):,} (no non-outlier topics to match against)."]

    # Score every outlier once against all non-outlier topic embeddings
    outlier_embeddings = np.asarray(embeddings[outlier_rows], dtype=np.float32)
    best_topics, best_scores = match_outlier_embeddings(topic_model, outlier_embeddings, center=True)
    metric = "centered cosine" if len(topic_ids) >= 2 else "cosine"
    quantiles = [float(value) for value in np.percentile(best_scores, [10, 25, 50, 75, 90])]
    quantile_text = "/".join(f"{value:.3f}" for value in quantiles)
    lines = [
        f"Outlier best-match {metric} p10/p25/p50/p75/p90: {quantile_text} "
        f"(total outliers: {len(outlier_rows):,})"
    ]

    selected_quantiles = quantiles if include_p10 else quantiles[1:]
    thresholds = list(dict.fromkeys(max(0.0, round(value, 3)) for value in selected_quantiles))
    for threshold in thresholds:
        matched_indices = np.flatnonzero((best_scores >= threshold) & (best_scores > 0))
        nr_remaining = len(outlier_rows) - len(matched_indices)
        lines.append(
            f"  thr={threshold:g}: reassign {len(matched_indices):,}, "
            f"remain {nr_remaining:,} ({nr_remaining / len(predictions):.1%})"
        )
        # Show the lowest-scoring matches so borderline assignments are visible
        borderline_indices = matched_indices[np.argsort(best_scores[matched_indices])[:nr_samples]]
        for index in borderline_indices:
            target_id = best_topics[int(index)]
            target_label = diagnostics.format_topic_label(topic_model.topics[target_id], nr_words=3)
            excerpt = truncate_text(docs[outlier_rows[int(index)]], max_chars)
            lines.append(f"    {best_scores[index]:.3f} -> T{target_id} ({target_label}): {excerpt}")
    return lines


def emit_or_save(
    text: str, output_path: Path, header_lines: list[str], *, always_write: bool = False
) -> None:
    """Print `text` when it fits within `INLINE_LIMIT_BYTES`, otherwise save it and print a pointer.

    When `text` fits inline and `always_write` is `False`, any stale file at
    `output_path` is removed so an earlier spilled output cannot be read by mistake.

    Arguments:
        text: Full formatted output text.
        output_path: File path inside the session directory for spilled output.
        header_lines: Short summary lines printed above the file pointer when spilling.
        always_write: Whether to write `output_path` even when printing inline.
    """
    raw_bytes = len(text.encode("utf-8"))
    if always_write or raw_bytes > INLINE_LIMIT_BYTES:
        output_path.write_text(text, encoding="utf-8")
    else:
        output_path.unlink(missing_ok=True)

    if raw_bytes <= INLINE_LIMIT_BYTES:
        print(text, end="")
        return

    nr_lines = text.count("\n")
    for line in header_lines:
        print(line)
    print(f"\nFull output ({raw_bytes:,} bytes, {nr_lines} lines) written to {output_path.resolve()}.")
