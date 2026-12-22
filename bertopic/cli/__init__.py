"""Command-line interface for batch, session-based BERTopic workflows."""

import argparse
import os
from pathlib import Path
import sys

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `bertopic` argument parser and its four subcommands.

    Returns:
        Configured `ArgumentParser` for the `bertopic` command.

    Examples:
    ```python
    from bertopic.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["show", "--history"])
    ```
    """
    parser = argparse.ArgumentParser(prog="bertopic", description="Session-based BERTopic CLI.")
    parser.add_argument("--session", help="Session folder (default: $BERTOPIC_SESSION or .bertopic).")

    # Allow `--session` either before or after the subcommand name
    shared_parser = argparse.ArgumentParser(add_help=False)
    shared_parser.add_argument("--session", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_command(name: str, help_text: str) -> argparse.ArgumentParser:
        return subparsers.add_parser(name, parents=[shared_parser], help=help_text)

    # 1. Cache embeddings and UMAP, sweep cluster sizes, fit, and write a compact digest
    prepare = add_command("prepare", "Cache UMAP, sweep HDBSCAN, fit a model, and write a digest.")
    prepare.add_argument("docs", nargs="?", help="Path to .jsonl, .ndjson, .csv, .tsv, or .txt documents.")
    prepare.add_argument("--text-col", help="Text column name for tabular files (default: text).")
    prepare.add_argument("--model", help="Embedding model name (default: BERTopic's default text model).")
    prepare.add_argument("--embeddings", help="Path to precomputed .npy document embeddings.")
    prepare.add_argument("--stop-words", help="Stop words: english, none, or a comma-separated list.")
    prepare.add_argument("--min-cluster-size", type=int, help="Explicit HDBSCAN min_cluster_size to fit.")
    prepare.add_argument("--min-samples", type=int, help="HDBSCAN min_samples override.")
    prepare.add_argument("--selection", choices=("eom", "leaf"), help="HDBSCAN cluster selection method.")
    prepare.add_argument("--sweep-sizes", help="Comma-separated min_cluster_size values to sweep.")
    prepare.add_argument("--seed", type=int, help="UMAP random_state (default: 42).")

    # 2. Apply a JSON edit and verification plan in a single atomic pass
    apply_cmd = add_command("apply", "Apply a JSON edit plan in one pass and print the diff.")
    apply_cmd.add_argument("plan", help="Path to a JSON edit plan file, or '-' to read from stdin.")

    # 3. Inspect specific topics, the compact topic table, or the recorded edit history
    show = add_command("show", "Inspect topics, print the compact topic table, or show edit history.")
    show.add_argument("ids", nargs="*", type=int, help="Topic IDs to inspect (omit for the topic table).")
    show.add_argument("--docs", type=int, default=1, help="Representative docs per topic (default: 1).")
    show.add_argument("--sample", type=int, default=3, help="Random member docs per topic (default: 3).")
    show.add_argument("--max-chars", type=int, default=100, help="Max chars per excerpt (default: 100).")
    show.add_argument("--aspect", default="Main", help="Aspect for the topic table (default: Main).")
    show.add_argument("--words", type=int, default=6, help="Keywords per row in the table (default: 6).")
    show.add_argument("--history", action="store_true", help="Print the recorded edit history.")

    # 4. Export and verify the clean safetensors model
    export = add_command("export", "Copy and verify the safetensors model out of the session.")
    export.add_argument("destination", help="Destination directory for the exported model.")
    export.add_argument("--assignments", help="Optional .jsonl or .csv path for document assignments.")
    export.add_argument("--id-col", help="Document ID column to include in --assignments.")
    export.add_argument("--summary", help="Optional Markdown path for overview stats and topic table.")
    export.add_argument("--clean", action="store_true", help="Remove the session folder after export.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the `bertopic` CLI and return a process exit code.

    Arguments:
        argv: Optional list of CLI arguments. Defaults to `sys.argv[1:]`.

    Returns:
        Exit code `0` on success, or `1` on a handled user, I/O, or check error.

    Examples:
    ```python
    from bertopic.cli import main

    exit_code = main(["show", "--history"])
    ```
    """
    args = build_parser().parse_args(argv)
    session_dir = Path(args.session or os.environ.get("BERTOPIC_SESSION") or ".bertopic")

    # Throttle tqdm before it is imported so long runs print progress without flooding logs
    previous_mininterval = os.environ.get("TQDM_MININTERVAL")
    if previous_mininterval is None:
        os.environ["TQDM_MININTERVAL"] = "10"

    try:
        # Import only the requested command after parsing so `--help` stays stdlib-only
        if args.command == "prepare":
            from bertopic.cli import _prepare

            handler = _prepare.prepare
        elif args.command == "apply":
            from bertopic.cli import _apply

            handler = _apply.apply
        else:
            from bertopic.cli import _inspect

            handler = _inspect.show if args.command == "show" else _inspect.export
        return handler(session_dir, args) or 0
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        if previous_mininterval is None:
            os.environ.pop("TQDM_MININTERVAL", None)
