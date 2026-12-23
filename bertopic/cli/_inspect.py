"""The `bertopic show` and `bertopic export` commands."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
from typing import TYPE_CHECKING, Any
import uuid

from bertopic.cli import _diagnostics as diagnostics
from bertopic.cli import _format as fmt
from bertopic.cli import _session as session

if TYPE_CHECKING:
    from bertopic._topics import Topics


def _is_within(candidate: Path, root: Path) -> bool:
    """Return `True` when `candidate` resolves to `root` or a path inside it.

    Arguments:
        candidate: Path to test.
        root: Already-resolved ancestor directory.

    Returns:
        Whether `candidate` equals or lies beneath `root`.
    """
    resolved = candidate.resolve()
    return resolved == root or root in resolved.parents


def _escape_markdown_cell(text: str) -> str:
    """Collapse whitespace and escape pipe characters for a Markdown table cell.

    Arguments:
        text: Raw cell string.

    Returns:
        Single-line string safe to place inside a Markdown table cell.
    """
    return fmt.normalize_text(text).replace("|", "\\|")


def _write_summary(summary_path: Path, topics: "Topics") -> None:
    """Write overview counts and a Markdown topic table to `summary_path`.

    Arguments:
        summary_path: Destination Markdown file path.
        topics: Fitted topic collection to summarize.
    """
    overview = diagnostics.diagnose_topics(topics, top=0)["overview"]
    nr_documents = overview["nr_documents"]
    aspects = [
        "Main",
        *sorted({name for topic in topics for name in topic.representations if name != "Main"}),
    ]
    headers = ["ID", "Count", "Share", "Label", *aspects]
    alignments = ["---:", "---:", "---:", ":---", *([":---"] * len(aspects))]

    lines = [
        "# Topic Model Summary",
        "",
        f"- Documents: {nr_documents:,}",
        f"- Topics: {overview['nr_topics']} (excluding outliers)",
        f"- Outliers: {overview['nr_outliers']:,} ({overview['outlier_pct']:.1f}%)",
        (
            "- Topic size (min/median/max): "
            f"{overview['size_min']}/{overview['size_median']:.0f}/{overview['size_max']}"
        ),
        f"- Unlabeled topics: {overview['unlabeled']}",
        f"- Size inversions: {overview['size_inversions']}",
        "",
        "| " + " | ".join(_escape_markdown_cell(header) for header in headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for topic_id in topics.topic_ids():
        topic = topics[topic_id]
        share = f"{100 * topic.nr_documents / nr_documents:.1f}%" if nr_documents else "0.0%"
        label = topic.custom_label or topic.zeroshot_label or ""
        cells = [
            str(topic_id),
            str(topic.nr_documents),
            share,
            _escape_markdown_cell(label),
            *(_escape_markdown_cell(fmt.format_representation(topic, aspect, 6)) for aspect in aspects),
        ]
        lines.append("| " + " | ".join(cells) + " |")

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_clean_targets(
    resolved_session: Path,
    session_config: dict[str, Any],
    destination: Path,
    assignments_path: Path | None,
    summary_path: Path | None,
) -> None:
    """Refuse `--clean` when removing the session would delete outputs, inputs, or the working directory.

    Arguments:
        resolved_session: Resolved session directory path.
        session_config: Parsed `session.json` dictionary.
        destination: Resolved export destination directory.
        assignments_path: Optional `--assignments` output path.
        summary_path: Optional `--summary` output path.
    """
    protected: list[tuple[str, Path]] = [
        ("destination", destination),
        ("current working directory", Path.cwd()),
        ("documents file", Path(session_config["docs"])),
    ]
    if assignments_path is not None:
        protected.append(("--assignments", assignments_path))
    if summary_path is not None:
        protected.append(("--summary", summary_path))

    cached_embeddings = (resolved_session / "embeddings.npy").resolve()
    embeddings_path = Path(session_config["embeddings"]).resolve()
    if embeddings_path != cached_embeddings:
        protected.append(("embeddings file", embeddings_path))

    for label_name, path in protected:
        if _is_within(path, resolved_session):
            raise ValueError(f"Cannot use --clean because {label_name} is inside {resolved_session}.")


def show(session_dir: Path, args: argparse.Namespace) -> None:
    """Inspect specific topics, print the compact topic table, or print the edit history.

    When topic `-1` is requested with `--sample` above zero, outlier-to-nearest-topic
    quantile bands (`p10` through `p90`) are appended once.

    Arguments:
        session_dir: Session directory containing `model/` (and `session.json` when sampling).
        args: Parsed `show` subcommand arguments.
    """
    if args.history and args.ids:
        raise ValueError("--history cannot be combined with topic IDs.")

    topic_model = session.load_model(session_dir)
    topics = topic_model.topics
    lines: list[str] = []

    # Format either the edit history, the compact full-model table, or detailed topic cards
    if args.history:
        summary_line = f"History: {len(topics.history)} step(s)."
        if not topics.history:
            lines.append(summary_line)
        for step, entry in enumerate(topics.history, start=1):
            params = json.dumps(entry.get("params", {}), separators=(",", ":"))
            if len(params) > 200:
                params = params[:197] + "..."
            counts = f"topics={entry['nr_topics']}  outliers={entry['nr_outliers']}"
            lines.append(f"{step}. {entry['action']}  {counts}  {params}")
    elif not args.ids:
        available_aspects = sorted({name for topic in topics for name in topic.representations})
        if args.aspect not in available_aspects:
            raise ValueError(f"Aspect {args.aspect!r} not found. Available aspects: {available_aspects}")
        selected_ids = topics.topic_ids()
        nr_documents = len(topics.predictions)
        nr_outliers = fmt.count_outliers(topics)
        nr_topics = len(topics.topic_ids(outliers=False))
        outlier_ratio = nr_outliers / nr_documents if nr_documents else 0.0
        has_labels = any(
            topics[topic_id].custom_label or topics[topic_id].zeroshot_label for topic_id in selected_ids
        )
        summary_line = f"Topics: {nr_topics} (plus {nr_outliers:,} outliers, {outlier_ratio:.1%})"
        lines.append(summary_line)
        lines.append(f"{'id':>4}  {'count':>6}  {'label | words' if has_labels else 'words'}")
        for topic_id in selected_ids:
            topic = topics[topic_id]
            label = topic.custom_label or topic.zeroshot_label or "-"
            label_prefix = f"{label} | " if has_labels else ""
            rendered = fmt.format_representation(topic, args.aspect, args.words)
            lines.append(f"{topic_id:>4}  {topic.nr_documents:>6}  {label_prefix}{rendered}")
    else:
        missing_ids = [topic_id for topic_id in args.ids if topic_id not in topics]
        if missing_ids:
            raise ValueError(f"Unknown topic ID(s): {missing_ids}")

        # Load the corpus only when extra random member documents are requested
        session_config: dict[str, Any] | None = None
        docs: list[str] | None = None
        rows_by_topic: dict[int, list[int]] = defaultdict(list)
        if args.sample > 0:
            session_config = session.read_session(session_dir)
            docs = session.load_documents(session_config, len(topics.predictions))
            rows_by_topic = fmt.group_rows_by_topic(topics.predictions, args.ids)

        for topic_id in args.ids:
            topic = topics[topic_id]
            label = topic.custom_label or topic.zeroshot_label
            heading = f"T{topic_id} (n={topic.nr_documents})"
            lines.append(f"{heading} | {label}" if label else heading)
            for aspect_name in topic.representations:
                lines.append(f"  {aspect_name}: {fmt.format_representation(topic, aspect_name, 10)}")
            for doc in topic.representative_documents[: max(args.docs, 0)]:
                lines.append(f"  rep: {fmt.truncate_text(doc, args.max_chars)}")
            if docs is not None:
                members = rows_by_topic.get(topic_id, [])
                for row_index in random.Random(42).sample(members, min(args.sample, len(members))):
                    lines.append(
                        f"  sample[{row_index}]: {fmt.truncate_text(docs[row_index], args.max_chars)}"
                    )
        # Append outlier-to-nearest-topic quantile bands once when sampling topic -1
        if -1 in args.ids and docs is not None and session_config is not None and topics[-1].nr_documents > 0:
            lines.append("")
            if topics.topic_ids(outliers=False):
                embeddings = session.load_embeddings(session_config, len(topics.predictions), mmap=True)
                lines.extend(
                    fmt.format_outlier_preview(
                        topic_model,
                        docs,
                        embeddings,
                        nr_samples=args.sample,
                        max_chars=args.max_chars,
                        include_p10=True,
                    )
                )
            else:
                lines.append(
                    f"Outliers: {topics[-1].nr_documents:,} (no non-outlier topics to match against)."
                )
        summary_line = (
            f"Showing {len(args.ids)} topic(s): {', '.join(f'T{topic_id}' for topic_id in args.ids)}"
        )

    # Hash the request arguments so parallel `show` calls never overwrite each other's spilled file
    key = json.dumps(
        [args.ids, args.docs, args.sample, args.max_chars, args.aspect, args.words, args.history]
    )
    suffix = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    fmt.emit_or_save("\n".join(lines) + "\n", session_dir / f"show_{suffix}.md", [summary_line])


def export(session_dir: Path, args: argparse.Namespace) -> None:
    """Copy and reload-verify the safetensors model, and optionally write assignments or a summary.

    Steps:
        1. Validate destination, output paths, `--clean` guards, and optional `--id-col`.
        2. Copy `model/` to a sibling staging folder, reload-verify it, and swap it in.
        3. Write optional `--assignments` and `--summary` files.
        4. Remove the session directory when `--clean` is set.

    Arguments:
        session_dir: Session directory containing `model/`.
        args: Parsed `export` subcommand arguments.
    """
    # 1. Validate paths, `--clean` safety, and optional document IDs before copying
    topics = session.load_model(session_dir).topics
    predictions = topics.predictions
    resolved_session = session_dir.resolve()
    model_dir = (session_dir / "model").resolve()
    destination = Path(args.destination).resolve()
    if _is_within(destination, model_dir) or _is_within(model_dir, destination):
        raise ValueError("Export destination must not contain or sit inside the session's model directory.")
    if _is_within(Path.cwd(), destination):
        raise ValueError("Export destination must not be or contain the current working directory.")
    if destination.exists() and not destination.is_dir():
        raise ValueError("Export destination exists and is not a directory.")

    assignments_path = Path(args.assignments) if args.assignments is not None else None
    if args.id_col is not None and assignments_path is None:
        raise ValueError("--id-col requires --assignments.")
    if assignments_path is not None:
        if assignments_path.suffix.lower() not in {".jsonl", ".csv"}:
            raise ValueError("--assignments must end with .jsonl or .csv.")
        if assignments_path.is_dir() or assignments_path.resolve() == destination:
            raise ValueError("--assignments must be a file path, not a directory.")

    summary_path = Path(args.summary) if args.summary is not None else None
    if summary_path is not None and (summary_path.is_dir() or summary_path.resolve() == destination):
        raise ValueError("--summary must be a file path, not a directory.")

    session_config = session.read_session(session_dir) if (args.clean or args.id_col is not None) else None
    if args.clean and session_config is not None:
        _validate_clean_targets(resolved_session, session_config, destination, assignments_path, summary_path)

    doc_ids: list[Any] | None = None
    if assignments_path is not None and args.id_col is not None and session_config is not None:
        doc_ids = session.load_column(Path(session_config["docs"]), args.id_col, as_text=False)
        if len(doc_ids) != len(predictions):
            raise ValueError(f"ID count ({len(doc_ids)}) does not match predictions ({len(predictions)}).")

    # 2. Stage, reload-verify without embedding weights, and swap into destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = destination.parent / f".{destination.name}.tmp.{uuid.uuid4().hex[:8]}"
    try:
        shutil.copytree(model_dir, staging_dir)
        reloaded = session.load_model(session_dir, model_dir=staging_dir).topics
        reloaded.check()
        if len(reloaded.predictions) != len(predictions) or reloaded.topic_ids() != topics.topic_ids():
            raise ValueError("Exported model did not match the session model after reload.")
        session.replace_directory(staging_dir, destination)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    non_outlier_ids = reloaded.topic_ids(outliers=False)
    nr_unlabeled = sum(
        not (reloaded[topic_id].custom_label or reloaded[topic_id].zeroshot_label)
        for topic_id in non_outlier_ids
    )
    print(f"Exported model to {destination}")
    print(
        f"Verified reload: {len(reloaded.predictions):,} docs, {len(non_outlier_ids)} topics, "
        f"{fmt.count_outliers(reloaded):,} outliers, {nr_unlabeled} unlabeled."
    )

    # 3. Write optional per-document assignments and Markdown summary
    if assignments_path is not None:
        assignments_path.parent.mkdir(parents=True, exist_ok=True)
        ids = doc_ids if doc_ids is not None else range(len(predictions))
        rows = (
            (doc_id, topic_id, topics[topic_id].custom_label or topics[topic_id].zeroshot_label or "")
            for doc_id, topic_id in zip(ids, predictions)
        )
        if assignments_path.suffix.lower() == ".jsonl":
            with assignments_path.open("w", encoding="utf-8") as file:
                for doc_id, topic_id, label_text in rows:
                    file.write(json.dumps({"id": doc_id, "topic": topic_id, "label": label_text}) + "\n")
        else:
            with assignments_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["id", "topic", "label"])
                writer.writerows(rows)
        print(f"Wrote assignments to {assignments_path}")

    if summary_path is not None:
        _write_summary(summary_path, topics)
        print(f"Wrote summary to {summary_path}")

    # 4. Remove the session directory only after all outputs succeeded
    if args.clean:
        shutil.rmtree(session_dir)
        print(f"Removed session directory {resolved_session}")
