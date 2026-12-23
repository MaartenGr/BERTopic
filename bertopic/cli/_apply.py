"""The `bertopic apply` command: JSON plan validation, batched edits, and checks."""

import argparse
import json
import math
from pathlib import Path
import random
import sys
from typing import TYPE_CHECKING, Any

import numpy as np

from bertopic._topics import TopicType
from bertopic.cli import _diagnostics as diagnostics
from bertopic.cli import _format as fmt
from bertopic.cli import _session as session

if TYPE_CHECKING:
    from bertopic import BERTopic
    from bertopic._topics import Topics

ALLOWED_PLAN_KEYS = frozenset(
    {
        "merge",
        "split",
        "delete",
        "outlier_threshold",
        "update",
        "labels",
        "sort",
        "check",
        "margin",
        "no_embed",
        "model",
    }
)
ALLOWED_UPDATE_KEYS = frozenset({"stop_words", "extra_stop_words", "max_features", "top_n_words"})


def _parse_int(value: Any, field_name: str, *, min_value: int | None = None) -> int:
    """Validate a strict JSON integer, rejecting booleans and floats.

    Arguments:
        value: Raw JSON value.
        field_name: Field name used in error messages.
        min_value: Optional inclusive lower bound.

    Returns:
        Validated Python integer.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{field_name} must be at least {min_value}, got {value}.")
    return value


def _parse_bool(value: Any, field_name: str) -> bool:
    """Validate a strict JSON boolean, rejecting strings and integers.

    Arguments:
        value: Raw JSON value.
        field_name: Field name used in error messages.

    Returns:
        Validated boolean.
    """
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean, got {value!r}.")
    return value


def _parse_non_negative_float(value: Any, field_name: str) -> float:
    """Validate a finite JSON number greater than or equal to zero.

    Arguments:
        value: Raw JSON value.
        field_name: Field name used in error messages.

    Returns:
        Validated float value.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{field_name} must be a finite number >= 0, got {value!r}.")
    return float(value)


def _parse_int_keyed_dict(raw: Any, field_name: str) -> dict[int, Any]:
    """Parse a JSON object whose keys are unique integer topic IDs.

    Arguments:
        raw: Raw JSON value.
        field_name: Field name used in error messages.

    Returns:
        Dictionary with normalized integer keys.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"{field_name} must be a JSON object keyed by topic ID.")
    parsed: dict[int, Any] = {}
    for raw_key, value in raw.items():
        try:
            topic_id = int(str(raw_key).strip())
        except ValueError as error:
            raise ValueError(f"{field_name} topic ID must be an integer, got {raw_key!r}.") from error
        if topic_id in parsed:
            raise ValueError(f"Topic {topic_id} listed more than once in {field_name}.")
        parsed[topic_id] = value
    return parsed


def _parse_words_field(
    value: Any, field_name: str, *, allow_keywords: bool = False
) -> str | list[str] | None:
    """Parse a stop-word JSON field from a string or a list of strings.

    Arguments:
        value: Raw JSON value.
        field_name: Field name used in error messages.
        allow_keywords: Whether `None`, `"none"`, and `"english"` are accepted.

    Returns:
        `None`, `"english"`, or a list of stripped non-empty words.
    """
    if value is None and allow_keywords:
        return None
    if isinstance(value, str):
        return fmt.parse_stop_words(value) if allow_keywords else fmt.parse_word_list(value)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        words = [item.strip() for item in value if item.strip()]
        return (words or None) if allow_keywords else words
    raise ValueError(f"{field_name} must be a string or a list of strings.")


def _parse_update_spec(raw_update: Any) -> dict[str, Any] | None:
    """Validate the `update` sub-object of an `apply` JSON plan.

    Arguments:
        raw_update: Raw JSON value for `"update"`.

    Returns:
        Normalized non-empty update dictionary, or `None` when no update is requested.
    """
    if not isinstance(raw_update, dict):
        raise ValueError("update must be a JSON object.")
    unknown = sorted(set(raw_update) - ALLOWED_UPDATE_KEYS)
    if unknown:
        raise ValueError(f"Unknown update key(s): {unknown}. Allowed: {sorted(ALLOWED_UPDATE_KEYS)}")

    spec: dict[str, Any] = {}
    if raw_update.get("top_n_words") is not None:
        spec["top_n_words"] = _parse_int(raw_update["top_n_words"], "update.top_n_words", min_value=1)
    if "max_features" in raw_update:
        raw_max = raw_update["max_features"]
        spec["max_features"] = (
            None if raw_max is None else _parse_int(raw_max, "update.max_features", min_value=1)
        )
    if "stop_words" in raw_update:
        spec["stop_words"] = _parse_words_field(
            raw_update["stop_words"], "update.stop_words", allow_keywords=True
        )
    if raw_update.get("extra_stop_words") is not None:
        extra_words = _parse_words_field(raw_update["extra_stop_words"], "update.extra_stop_words")
        if extra_words:
            spec["extra_stop_words"] = extra_words
    return spec or None


def _parse_plan(raw_text: str) -> dict[str, Any]:
    """Parse and type-check a JSON edit plan before loading the session model.

    Arguments:
        raw_text: Raw JSON string from a file or stdin.

    Returns:
        Normalized plan dictionary containing every supported key.
    """
    raw_plan = json.loads(raw_text)
    if not isinstance(raw_plan, dict):
        raise ValueError("Edit plan must be a JSON object.")
    unknown = sorted(set(raw_plan) - ALLOWED_PLAN_KEYS)
    if unknown:
        raise ValueError(f"Unknown plan key(s): {unknown}. Allowed: {sorted(ALLOWED_PLAN_KEYS)}")

    raw_merges = raw_plan.get("merge")
    if raw_merges is not None and (
        not isinstance(raw_merges, list) or any(not isinstance(group, list) for group in raw_merges)
    ):
        raise ValueError("merge must be a list of topic ID lists.")
    merges = [[_parse_int(topic_id, "merge") for topic_id in group] for group in (raw_merges or ())]

    raw_splits = raw_plan.get("split")
    splits = (
        {
            topic_id: _parse_int(count, f"split[{topic_id}]", min_value=2)
            for topic_id, count in _parse_int_keyed_dict(raw_splits, "split").items()
        }
        if raw_splits is not None
        else {}
    )

    raw_deletes = raw_plan.get("delete")
    if raw_deletes is not None and not isinstance(raw_deletes, list):
        raise ValueError("delete must be a list of topic IDs.")
    deletes = list(dict.fromkeys(_parse_int(topic_id, "delete") for topic_id in (raw_deletes or ())))

    raw_labels = raw_plan.get("labels")
    labels: dict[int, str] = {}
    for topic_id, label_text in (
        _parse_int_keyed_dict(raw_labels, "labels") if raw_labels is not None else {}
    ).items():
        if not isinstance(label_text, str) or not label_text.strip():
            raise ValueError(f"Label for topic {topic_id} must be a non-empty string.")
        labels[topic_id] = label_text.strip()

    raw_model = raw_plan.get("model")
    if raw_model is not None and (not isinstance(raw_model, str) or not raw_model.strip()):
        raise ValueError("model must be a non-empty string.")

    raw_threshold = raw_plan.get("outlier_threshold")
    raw_update = raw_plan.get("update")
    return {
        "merge": merges,
        "split": splits,
        "delete": deletes,
        "outlier_threshold": (
            None if raw_threshold is None else _parse_non_negative_float(raw_threshold, "outlier_threshold")
        ),
        "update": None if raw_update is None else _parse_update_spec(raw_update),
        "labels": labels,
        "sort": _parse_bool(raw_plan.get("sort", False), "sort"),
        "check": _parse_bool(raw_plan.get("check", False), "check"),
        "margin": _parse_non_negative_float(raw_plan.get("margin", 0.1), "margin"),
        "no_embed": _parse_bool(raw_plan.get("no_embed", False), "no_embed"),
        "model": raw_model.strip() if raw_model is not None else None,
    }


def _validate_plan(plan: dict[str, Any], topics: "Topics", embedding_model_name: str | None) -> None:
    """Simulate topic IDs across plan steps so invalid plans fail before loading inputs.

    Arguments:
        plan: Parsed plan dictionary from `_parse_plan`.
        topics: Current fitted `Topics` collection.
        embedding_model_name: Resolved embedding model name, or `None`.
    """
    sizes = {topic.id: topic.nr_documents for topic in topics}
    labeled = {topic.id for topic in topics if topic.custom_label or topic.zeroshot_label}
    zeroshot_labels = {
        topic.id: bool(topic.zeroshot_label) for topic in topics if topic.topic_type == TopicType.ZERO_SHOT
    }

    # 1. Validate merge groups and track surviving IDs and cleared labels
    seen_merged: set[int] = set()
    for group in plan["merge"]:
        if len(group) < 2:
            raise ValueError(f"Each merge group needs at least 2 topic IDs, got {group}.")
        for topic_id in group:
            if topic_id in seen_merged:
                raise ValueError(f"Topic {topic_id} appears more than once in merge.")
            if topic_id not in sizes:
                raise ValueError(f"Topic {topic_id} does not exist.")
            seen_merged.add(topic_id)
        kept_id = group[0]
        keeps_zeroshot = (
            kept_id != -1
            and all(topic_id in zeroshot_labels for topic_id in group)
            and zeroshot_labels[max(group, key=lambda topic_id: sizes[topic_id])]
        )
        sizes[kept_id] = sum(sizes[topic_id] for topic_id in group)
        for topic_id in group[1:]:
            del sizes[topic_id]
            labeled.discard(topic_id)
        if kept_id != -1:
            labeled.discard(kept_id)
            if keeps_zeroshot:
                labeled.add(kept_id)

    # 2. Validate batch splits against post-merge IDs and reserve fresh child IDs
    for topic_id, count in plan["split"].items():
        if topic_id not in sizes:
            raise ValueError(f"Topic {topic_id} does not exist.")
        if sizes[topic_id] < count:
            raise ValueError(
                f"Topic {topic_id} has {sizes[topic_id]} document(s) and cannot be split into {count}."
            )
    next_id = max([-1, *sizes]) + 1
    for topic_id, count in plan["split"].items():
        del sizes[topic_id]
        labeled.discard(topic_id)
        for new_id in range(next_id, next_id + count):
            sizes[new_id] = 1
        next_id += count

    # 3. Validate deletions into -1
    if -1 in plan["delete"]:
        raise ValueError("Cannot delete the outlier topic (-1).")
    missing_deletes = [topic_id for topic_id in plan["delete"] if topic_id not in sizes]
    if missing_deletes:
        raise ValueError(f"Unknown topic ID(s): {missing_deletes}")
    for topic_id in plan["delete"]:
        sizes[-1] = sizes.get(-1, 0) + sizes.pop(topic_id)
        labeled.discard(topic_id)

    # 4. Validate outlier reassignment target availability
    non_outlier_ids = [topic_id for topic_id in sizes if topic_id != -1]
    if plan["outlier_threshold"] is not None and sizes.get(-1, 0) > 0 and not non_outlier_ids:
        raise ValueError("No non-outlier topics to reassign outliers to.")

    # 5. Validate label targets and embedder availability for label-swap checking
    missing_labels = [topic_id for topic_id in plan["labels"] if topic_id not in sizes]
    if missing_labels:
        raise ValueError(f"Unknown topic ID(s): {missing_labels}")
    labeled.update(plan["labels"])

    has_labels = any(topic_id in labeled for topic_id in non_outlier_ids)
    if (
        plan["check"]
        and not plan["no_embed"]
        and len(non_outlier_ids) >= 2
        and has_labels
        and not embedding_model_name
    ):
        raise ValueError('No embedding model recorded in the session. Set "model" or "no_embed": true.')


def _build_vectorizer(topic_model: "BERTopic", update_spec: dict[str, Any]) -> Any:
    """Build a replacement `CountVectorizer`, preserving omitted settings.

    Arguments:
        topic_model: Fitted `BERTopic` model whose vectorizer supplies defaults.
        update_spec: Validated non-empty `update` dictionary.

    Returns:
        A new `CountVectorizer`, or `None` when only `top_n_words` changed.
    """
    overrides: dict[str, Any] = {}
    if "max_features" in update_spec:
        overrides["max_features"] = update_spec["max_features"]
    if "stop_words" in update_spec:
        overrides["stop_words"] = update_spec["stop_words"]
    extra_stop_words = update_spec.get("extra_stop_words")
    if not overrides and not extra_stop_words:
        return None

    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    vectorizer_params = {**topic_model.vectorizer_model.get_params(), **overrides}
    if extra_stop_words:
        current = vectorizer_params["stop_words"]
        base = ENGLISH_STOP_WORDS if current == "english" else (current or ())
        vectorizer_params["stop_words"] = sorted({*base, *extra_stop_words})
    return CountVectorizer(**vectorizer_params)


def _format_structural_diff(
    topics: "Topics",
    docs: list[str] | None,
    merges: list[list[int]],
    labeled_before_merge: set[int],
    created_splits: dict[int, list[int]],
    labels: dict[int, str],
) -> tuple[list[str], set[int]]:
    """Format merge and split summaries using post-update topic representations.

    Arguments:
        topics: Topic collection after steps 1 through 5 (before `labels` and `sort`).
        docs: Loaded documents (present whenever `created_splits` is non-empty).
        merges: Merge groups executed in step 1.
        labeled_before_merge: Kept topic IDs that had a `custom_label` before step 1.
        created_splits: Mapping from split parent ID to created child IDs from step 2.
        labels: New labels about to be applied in step 6.

    Returns:
        Tuple of `(diff_lines, printed_ids)` for surviving topics shown in the diff.
    """
    lines: list[str] = []
    printed_ids: set[int] = set()

    if merges:
        lines.append(f"Merged {len(merges)} group(s):")
        for group in merges:
            kept_id = group[0]
            if kept_id not in topics:
                lines.append(f"  T{kept_id} (from {group}; removed by a subsequent step)")
                continue
            printed_ids.add(kept_id)
            topic = topics[kept_id]
            words = ", ".join(fmt.get_representation_words(topic, "Main", 6))
            lost_label = kept_id in labeled_before_merge and not topic.custom_label and kept_id not in labels
            cleared = " (label cleared)" if lost_label else ""
            lines.append(f"  T{kept_id} (n={topic.nr_documents}, from {group}){cleared}: {words}")

    if created_splits and docs is not None:
        surviving_new = [
            new_id for new_ids in created_splits.values() for new_id in new_ids if new_id in topics
        ]
        rows_by_topic = fmt.group_rows_by_topic(topics.predictions, surviving_new)
        lines.append(f"Split {len(created_splits)} topic(s):")
        for old_id, new_ids in created_splits.items():
            lines.append(f"  T{old_id} -> {', '.join(f'T{new_id}' for new_id in new_ids)}")
            for new_id in new_ids:
                if new_id not in topics:
                    lines.append(f"    T{new_id} (removed by a subsequent step)")
                    continue
                printed_ids.add(new_id)
                topic = topics[new_id]
                words = ", ".join(fmt.get_representation_words(topic, "Main", 6))
                lines.append(f"    T{new_id} (n={topic.nr_documents}): {words}")
                seen: set[str] = set()
                for rep in fmt.pick_distinct_excerpts(
                    topic.representative_documents, 1, fmt.EXCERPT_CHARS, seen
                ):
                    lines.append(f"      rep: {rep}")
                members = rows_by_topic.get(new_id, [])
                pool = random.Random(42 + new_id).sample(members, min(4, len(members)))
                for sample in fmt.pick_distinct_excerpts(
                    (docs[index] for index in pool), 2, fmt.EXCERPT_CHARS, seen
                ):
                    lines.append(f"      sample: {sample}")

    return lines, printed_ids


def _run_check(
    topic_model: "BERTopic",
    session_config: dict[str, Any],
    docs: list[str] | None,
    embeddings: np.ndarray | None,
    *,
    embedding_model_name: str | None,
    no_embed: bool,
    margin: float,
) -> tuple[list[str], list[str], str]:
    """Run invariant, input-alignment, `transform`, and label checks on `topic_model`.

    Arguments:
        topic_model: Fitted `BERTopic` model to verify.
        session_config: Parsed `session.json` dictionary.
        docs: Already-loaded documents, or `None` to load and verify them.
        embeddings: Already-loaded embeddings, or `None` to memory-map and verify them.
        embedding_model_name: Embedding model identifier for label-swap checks, or `None`.
        no_embed: Whether to skip the embedding-based label-swap check.
        margin: Minimum cosine-similarity lead another topic needs to flag a label.

    Returns:
        Tuple of `(errors, warnings_list, status_line)`.
    """
    # 1. Verify Topics invariants and alignment with session documents and embeddings
    errors: list[str] = []
    nr_documents = len(topic_model.topics.predictions)
    try:
        topic_model.topics.check()
    except ValueError as error:
        errors.append(str(error))

    if docs is None:
        try:
            docs = session.load_documents(session_config, nr_documents)
        except (ValueError, OSError) as error:
            errors.append(str(error))
    if embeddings is None:
        try:
            embeddings = session.load_embeddings(session_config, nr_documents, mmap=True)
        except (ValueError, OSError) as error:
            errors.append(str(error))

    # 2. Run a short transform smoke test when invariants and inputs are valid
    if docs is not None and embeddings is not None and not errors:
        sample_count = min(2, nr_documents)
        try:
            predicted, _ = topic_model.transform(
                docs[:sample_count], embeddings=np.asarray(embeddings[:sample_count])
            )
            if len(predicted) != sample_count or any(
                int(topic_id) not in topic_model.topics for topic_id in predicted
            ):
                errors.append("transform returned unexpected topic IDs.")
        except Exception as error:
            errors.append(f"transform failed: {error}")

    # 3. Check missing labels, duplicates, size inversions, and possible label swaps
    topic_ids = topic_model.topics.topic_ids(outliers=False)
    has_labels = any(
        topic_model.topics[topic_id].custom_label or topic_model.topics[topic_id].zeroshot_label
        for topic_id in topic_ids
    )
    embedding_model = None
    if not no_embed and len(topic_ids) >= 2 and has_labels and not errors:
        embedding_model = session.load_embedding_model(embedding_model_name)

    report = diagnostics.check_topics(topic_model.topics, embedding_model=embedding_model, margin=margin)
    warnings_list: list[str] = []
    if report["missing_labels"]:
        warnings_list.append(
            f"{len(report['missing_labels'])} unlabeled topic(s): {report['missing_labels'][:20]}"
        )
    for label_text, matching_ids in report["duplicate_labels"].items():
        warnings_list.append(f"Duplicate label {label_text!r} on {matching_ids}")
    if report["size_inversions"]:
        warnings_list.append(f'{report["size_inversions"]} size inversion(s) (pass "sort": true).')
    metric_name = "centered cosine" if report["centered"] else "cosine"
    for item in report["flagged_labels"]:
        own_topic = topic_model.topics[item["topic"]]
        best_topic = topic_model.topics[item["best_topic"]]
        own_words = ", ".join(fmt.get_representation_words(own_topic, "Main", 5))
        best_words = ", ".join(fmt.get_representation_words(best_topic, "Main", 5))
        best_name = best_topic.custom_label or best_topic.zeroshot_label
        best_label = f" {best_name!r}" if best_name else " (unlabeled)"
        warnings_list.append(
            f"T{own_topic.id} {item['label']!r} [{own_words}] matches "
            f"T{best_topic.id}{best_label} [{best_words}] better "
            f"({metric_name} {item['best_similarity']:.3f} vs {item['own_similarity']:.3f})"
        )

    status = "FAILED" if errors else "OK"
    status_line = f"Check {status}: {len(errors)} error(s), {len(warnings_list)} warning(s)."
    return errors, warnings_list, status_line


def _format_post_edit_notes(
    topic_model: "BERTopic",
    report: dict[str, Any],
    session_config: dict[str, Any],
    docs: list[str] | None,
    embeddings: np.ndarray | None,
    printed_ids: set[int],
    *,
    has_structural: bool,
    show_outlier_preview: bool,
    do_check: bool,
) -> tuple[list[str], list[str] | None, np.ndarray | None]:
    """Format closest remaining pairs, optional outlier preview, and remaining unlabeled IDs.

    Arguments:
        topic_model: Updated `BERTopic` model.
        report: Output of `diagnostics.diagnose_topics`.
        session_config: Parsed `session.json` dictionary.
        docs: Already-loaded documents, or `None`.
        embeddings: Already-loaded embeddings, or `None`.
        printed_ids: Topic IDs already shown in the merge/split diff (post-sort).
        has_structural: Whether `merge`, `split`, or `delete` ran.
        show_outlier_preview: Whether to append fresh outlier cosine quantiles.
        do_check: Whether `check` runs next (suppresses redundant unlabeled/outlier lines).

    Returns:
        Tuple of `(lines, docs, embeddings)` including any lazily loaded inputs.
    """
    lines: list[str] = []
    nr_documents = len(topic_model.topics.predictions)
    if has_structural and report["most_similar_pairs"]:
        pair_median = report["pair_similarity_median"]
        pair_metric = "centered cosine" if report["overview"]["nr_topics"] >= 3 else "cosine"
        pair_note = f" ({pair_metric}, median {pair_median:.3f})" if pair_median is not None else ""
        lines.append(f"Closest remaining pairs{pair_note}:")
        for pair in report["most_similar_pairs"]:
            first_id, second_id = pair["first_topic"], pair["second_topic"]
            first_label = diagnostics.format_topic_label(topic_model.topics[first_id], 4)
            second_label = diagnostics.format_topic_label(topic_model.topics[second_id], 4)
            lines.append(
                f"  {pair['similarity']:.3f}  T{first_id} ({first_label}) <-> T{second_id} ({second_label})"
            )

    if show_outlier_preview and -1 in topic_model.topics:
        if docs is None:
            docs = session.load_documents(session_config, nr_documents)
        if embeddings is None:
            embeddings = session.load_embeddings(session_config, nr_documents, mmap=True)
        lines.extend(fmt.format_outlier_preview(topic_model, docs, embeddings, nr_samples=2))

    if not do_check:
        unlabeled = [
            topic_id
            for topic_id in topic_model.topics.topic_ids(outliers=False)
            if not (topic_model.topics[topic_id].custom_label or topic_model.topics[topic_id].zeroshot_label)
        ]
        remaining = [topic_id for topic_id in unlabeled if topic_id not in printed_ids]
        if remaining and len(remaining) <= 25:
            lines.append(
                f"Other unlabeled ({len(remaining)}): " + ", ".join(f"T{topic_id}" for topic_id in remaining)
            )
        elif remaining:
            lines.append(f"Unlabeled total: {len(unlabeled)} ({len(remaining)} unchanged from digest).")

    return lines, docs, embeddings


def apply(session_dir: Path, args: argparse.Namespace) -> int:
    """Apply a JSON edit and check plan in one atomic pass and print only the diff.

    Steps (all optional, executed in order, keeping untouched IDs fixed until `sort`):
        1. `merge`: merge topic ID groups (keeping the first ID of each group).
        2. `split`: split topics into sub-topics with K-Means.
        3. `delete`: move topics to the outlier topic (`-1`).
        4. `outlier_threshold`: match outliers above a centered cosine threshold
           (uncentered when only one non-outlier topic exists).
        5. `update`: update stop words, `max_features`, or `top_n_words` (combined into
           one `update_topics` call with step 4 when both run).
        6. `labels`: set custom topic labels using pre-sort IDs.
        7. `sort`: renumber topics by descending size and print the ID mapping.
        8. `check`: verify invariants, alignment, `transform`, and labels; save only if
           no check errors occurred (warnings still save and exit `0`).

    Arguments:
        session_dir: Session directory storing `session.json` and `model/`.
        args: Parsed `apply` subcommand arguments.

    Returns:
        Exit code `0` on success, or `1` when `check` reports errors.
    """
    raw_text = sys.stdin.read() if args.plan == "-" else Path(args.plan).read_text(encoding="utf-8")
    plan = _parse_plan(raw_text)

    session_config = session.read_session(session_dir)
    topic_model = session.load_model(session_dir)
    nr_documents = len(topic_model.topics.predictions)
    embedding_model_name = plan["model"] or session_config.get("embedding_model")
    model_changed = plan["model"] is not None and plan["model"] != session_config.get("embedding_model")

    # Validate topic IDs, cross-step conflicts, and required embedder before loading inputs
    _validate_plan(plan, topic_model.topics, embedding_model_name)

    merges, splits, deletes = plan["merge"], plan["split"], plan["delete"]
    outlier_threshold, update_spec = plan["outlier_threshold"], plan["update"]
    labels, do_sort, do_check = plan["labels"], plan["sort"], plan["check"]
    has_structural = bool(merges or splits or deletes)

    # Load documents only for edits that need them; memory-map embeddings only for split/outliers
    need_docs = bool(merges or splits or outlier_threshold is not None or update_spec is not None)
    need_embeddings = bool(splits or outlier_threshold is not None)
    docs = session.load_documents(session_config, nr_documents) if need_docs else None
    embeddings = session.load_embeddings(session_config, nr_documents, mmap=True) if need_embeddings else None

    mutated = False
    step_lines: list[str] = []

    # 1. Merge topic groups (remembering prior custom labels to report cleared ones accurately)
    labeled_before_merge = {group[0] for group in merges if topic_model.topics[group[0]].custom_label}
    if merges:
        topic_model.merge_topics(docs, merges, renumber=False)
        mutated = True

    # 2. Split topics into sub-topics in one pass
    created_splits: dict[int, list[int]] = {}
    if splits:
        created_splits = topic_model.split_topics(docs, splits, embeddings=embeddings, renumber=False)
        mutated = True

    # 3. Delete topics into the outlier topic (-1)
    if deletes:
        topic_model.delete_topics(deletes, renumber=False)
        mutated = True
        step_lines.append(f"Deleted {deletes}; outliers now {fmt.count_outliers(topic_model.topics):,}.")

    # 4. Match outliers against topic embeddings above the chosen centered cosine threshold
    pending_topics: list[int] | None = None
    if outlier_threshold is not None:
        predictions = topic_model.topics.predictions
        outlier_rows = [index for index, topic_id in enumerate(predictions) if topic_id == -1]
        if not outlier_rows:
            step_lines.append("Outliers: 0 to reassign.")
        else:
            from bertopic.variations._outliers import match_outlier_embeddings

            outlier_embeddings = np.asarray(embeddings[outlier_rows], dtype=np.float32)
            best_topics, best_scores = match_outlier_embeddings(topic_model, outlier_embeddings, center=True)
            matched_indices = np.flatnonzero((best_scores >= outlier_threshold) & (best_scores > 0))
            if len(matched_indices) > 0:
                pending_topics = list(predictions)
                for index in matched_indices:
                    pending_topics[outlier_rows[int(index)]] = best_topics[int(index)]
            nr_reassigned = len(matched_indices)
            nr_remaining = len(outlier_rows) - nr_reassigned
            step_lines.append(
                f"Outliers thr={outlier_threshold:g}: reassigned {nr_reassigned:,}, "
                f"remain {nr_remaining:,} ({nr_remaining / nr_documents:.1%})."
            )

    # 5. Apply outlier reassignments and/or vectorizer updates in one update_topics call
    if update_spec is not None or pending_topics is not None:
        vectorizer_model = _build_vectorizer(topic_model, update_spec) if update_spec is not None else None
        top_n_words = update_spec.get("top_n_words") if update_spec is not None else None
        topic_model.update_topics(
            docs,
            topics=pending_topics,
            top_n_words=top_n_words,
            vectorizer_model=vectorizer_model,
            embeddings=embeddings,
        )
        mutated = True
        if update_spec is not None:
            vocab_size = len(topic_model.vectorizer_model.vocabulary_)
            step_lines.append(f"Updated: vocab {vocab_size:,}, top_n_words={topic_model.top_n_words}.")

    # Render merge and split summaries after step 5 so keywords reflect any vectorizer update
    diff_lines, printed_ids = _format_structural_diff(
        topic_model.topics, docs, merges, labeled_before_merge, created_splits, labels
    )
    out_lines = [*diff_lines, *step_lines]

    # 6. Set custom labels before sorting so IDs match what the caller inspected
    if labels:
        topic_model.set_topic_labels(labels)
        mutated = True
        out_lines.append(f"Labeled {len(labels)} topic(s).")

    # 7. Sort topics by descending size, keeping labels attached, and print changed IDs
    if do_sort:
        mapping = topic_model.sort_topics()
        changed_ids = [(old_id, new_id) for old_id, new_id in sorted(mapping.items()) if old_id != new_id]
        if changed_ids:
            mutated = True
            printed_ids = {mapping[topic_id] for topic_id in printed_ids if topic_id in mapping}
            mapping_text = ", ".join(f"T{old_id}->T{new_id}" for old_id, new_id in changed_ids)
            out_lines.append(f"Sorted: renumbered {len(changed_ids)} topic(s) ({mapping_text}).")
        else:
            out_lines.append("Sorted: renumbered 0 topic(s).")

    # Append compact post-edit diagnostics
    report = diagnostics.diagnose_topics(topic_model.topics, top=6 if has_structural else 0)
    header = fmt.format_overview(report["overview"])
    note_lines, docs, embeddings = _format_post_edit_notes(
        topic_model,
        report,
        session_config,
        docs,
        embeddings,
        printed_ids,
        has_structural=has_structural,
        show_outlier_preview=has_structural and outlier_threshold is None and not do_check,
        do_check=do_check,
    )
    out_lines.extend(note_lines)

    # 8. Optionally check the model, then save once only when no check errors occurred
    header_lines = [header]
    check_errors: list[str] = []
    if do_check:
        check_errors, check_warnings, status_line = _run_check(
            topic_model,
            session_config,
            docs,
            embeddings,
            embedding_model_name=embedding_model_name,
            no_embed=plan["no_embed"],
            margin=plan["margin"],
        )
        header_lines.append(status_line)
        out_lines.append(status_line)
        out_lines.extend(f"  ERROR: {message}" for message in check_errors)
        out_lines.extend(f"  WARN: {message}" for message in check_warnings)

    if (mutated or model_changed) and not check_errors:
        session.save_model(topic_model, session_dir, embedding_model_name)
        if model_changed:
            session.write_session(session_dir, {**session_config, "embedding_model": embedding_model_name})
    elif (mutated or model_changed) and check_errors:
        not_saved = "Changes were not saved because check reported errors."
        header_lines.append(not_saved)
        out_lines.append(not_saved)

    body = "\n".join([header, *out_lines]) + "\n"
    fmt.emit_or_save(body, session_dir / "last_apply.md", header_lines)
    return 1 if check_errors else 0
