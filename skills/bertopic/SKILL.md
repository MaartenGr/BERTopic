---
name: bertopic
description: Build, inspect, curate, label, validate, and export BERTopic topic models in 2 to 3 compact rounds using the bertopic CLI (prepare, apply, show, export) and Python API. Use when discovering topics in a document collection, refining clusters (merging, splitting, deleting, handling outliers), tuning representations, or running BERTopic variations and visualizations.
---

# BERTopic

Build a clean, well-labeled topic model in **2 to 3 rounds** using four commands: `prepare`, `apply`, `show`, and `export`. Read the full digest once, batch edits into one JSON plan, inspect only the diff, label and verify, and export. Do not stop after one fit, and do not refit to apply edits (refitting resets `history_`). For a few hundred short texts needing no `transform`, group them directly instead.

Session state lives in `.bertopic` (pass `--session <dir>` before or after the subcommand, or set `BERTOPIC_SESSION`): `session.json` (pointers and file-stat fingerprints only; the corpus is never copied or saved), cached `embeddings.npy` (only when computed by `prepare`) and `reduced.npy`, `model/` (`safetensors` + c-TF-IDF), and `digest.md`. In-place edits to the documents or external embeddings file invalidate the affected cache on the next `prepare`. Inputs: `.jsonl`, `.ndjson`, `.csv`, `.tsv` (`--text-col`, default `text`), or `.txt` (one document per line). Outputs above 8,500 bytes are written to a file inside the session folder with a pointer printed to stdout; read that file once. All 4 commands and flags are listed below; skip `--help`.

## Round 1: Prepare and read the digest

Split very long documents into paragraphs or sentences for finer topics (default cap: 1,024 tokens). `prepare` validates inputs, caches embeddings and 5D cosine UMAP (`--seed`, default `42`), runs an auto-scaled HDBSCAN sweep (with `largest_cluster_words` so you can tell a real dominant topic from a collapse), fits a default, and writes `digest.md`: every topic (size, `mean_sim`, 6 keywords, 1 excerpt, or up to 3 short excerpts when median document length is at most 160 chars and there are at most 120 topics), closest pairs with contrasting words and an extra sample, spread-out and large topics with 3 random samples, and outlier cosine quantiles with borderline samples. Similarities use centered cosine on the mean non-outlier topic embedding (`mean_sim` and outlier quantiles for 2+ topics, closest pairs for 3+ topics, so pair medians sit near zero or slightly negative); smaller topic counts stay uncentered.

```bash
bertopic prepare docs.jsonl --text-col text --stop-words english
bertopic prepare docs.jsonl --text-col text --embeddings embeddings.npy --model google/embeddinggemma-2 --stop-words english
```

- **Embedding model:** Default `--model` is `google/embeddinggemma-2` (text-only, `Clustering` prompt, 100+ languages; recommended for English and multilingual). On CPU it is slower on multi-paragraph text; `sentence-transformers/all-MiniLM-L6-v2` is a fast English fallback. Progress updates every ~10s (override `TQDM_MININTERVAL`). Pass `--model` with `--embeddings` for `sentence-transformers` models, or omit it for other backends and pass `"no_embed": true` in `apply`.
- **Stop words:** Pass `--stop-words english` only for English (else omit, `none`, or a comma-separated list). Saved across refits of the same corpus and reset when documents change (or cleared with `--stop-words none`).
- **Choosing granularity:** Re-run `prepare` (omitting `docs`) with `--min-cluster-size <n> [--min-samples <m>] [--selection eom|leaf]` (reuses cached UMAP; pass `--sweep-sizes 10,20,40` to sweep custom sizes) only when the default collapsed unrelated subjects into a catch-all, is heavily over-fragmented, or misses a requested granularity. The sweep runs whenever `--min-cluster-size` is omitted or `--sweep-sizes` is set, respecting `--selection` and `--min-samples`. **A large cluster (such as 15% to 25% of the corpus) is often a genuine dominant topic** when its keywords and samples share one coherent theme; do not switch to `leaf` or smaller `min_samples` just because `max` looks big. When the user asks for a rough or exact topic count, pick the closest sweep row and finish adjusting with `merge` and `split`.
- **Optional drill-down:** The digest already covers every topic and flagged candidate. Call `bertopic show` only for genuinely ambiguous topics, batching IDs into one call. Run `bertopic show -1 --sample 5` to inspect `p10` to `p90` outlier-to-nearest-topic bands instead of reading `topics.json` or `safetensors` in Python (`--sample 0` skips loading `session.json`, docs, and embeddings). Run one `show` call per shell command without chaining extra `show` calls or large Python prints so the 8,500-byte spill guard applies. Never scan every topic or re-inspect unchanged topics.

```bash
bertopic show 0 3 11 --docs 1 --sample 3 --max-chars 100
bertopic show --aspect Main --words 6
bertopic show --history
```

Omitting IDs prints the compact topic table (useful after Python edits or adding a representation aspect); `--history` prints the recorded edit trajectory (cannot be combined with topic IDs).

## Round 2: Batch-apply edits

Send **one** JSON plan to `bertopic apply -` (or a file path). All keys are optional, type-checked and simulated across steps before loading documents or embeddings, and executed in this exact order inside one process, keeping untouched IDs fixed until `sort`. The model is saved atomically only if every step succeeds and `check` reports no errors (warnings still save and exit `0`):

1. `"merge"`: `[[a, b], [c, d, e]]` (keeps the first ID of each group). Merge only when topics cover the same subject; keep distinct sub-topics. Merging clears custom labels on non-outlier merged topics, so include the kept ID in `"labels"`; merging into `-1` keeps `-1`'s custom label, and merging only zero-shot topics keeps the largest topic's `zeroshot_label`.
2. `"split"`: `{"0": 2, "6": 3}` (K-Means into `k` sub-topics, including `"-1"` to cluster outliers; new IDs start at `max([-1, *topic_ids]) + 1`). Split only when a topic clearly mixes distinct subjects or to meet a finer requested granularity. Do not put a split parent ID in `"labels"` in the same call.
3. `"delete"`: `[14, 27]` (moves boilerplate, spam, or incoherent junk to `-1`; keep real niche topics).
4. `"outlier_threshold"`: `0.55` (finite float `>= 0`). Matches outliers using centered cosine similarity when 2+ non-outlier topics exist (uncentered cosine when 1 exists), so pick from the `p10/p25/p50/p75/p90` quantiles and borderline samples in the digest or `apply` diff (2 samples per band for `p25` to `p90`; run `bertopic show -1 --sample 5` only if you need `p10` or more samples). Choose the lowest threshold where borderline docs genuinely fit; omit to keep outliers in `-1`, or wait for Round 3 after heavy edits. If a clean corpus still holds cohesive small pockets in `-1`, use `"split": {"-1": k}` (then delete or merge weak children) instead of forcing a loose threshold.
5. `"update"`: `{"stop_words": "english", "extra_stop_words": ["..."], "max_features": 50000, "top_n_words": 10}`. All sub-keys are optional; omitted ones keep current values, `{}` is a no-op, `null` clears `stop_words` or `max_features`, and `update` combines with `outlier_threshold` into one `update_topics` call. `stop_words` accepts `"english"`, `"none"`, `null`, a comma-separated string, or a list of strings. `extra_stop_words` is additive (list or comma-separated string); use it for markup, contractions, or boilerplate.
6. `"labels"`: `{"-1": "Outliers", "1": "Clear Specific Label"}` (runs before `sort`; omit `"-1"` if no outliers exist or if `outlier_threshold` in the same call may reassign all outliers, because removing `-1` makes labeling `"-1"` fail at runtime). Label untouched and merged topics in Round 2, or all topics in Round 3. Keep labels concise, specific, and distinct.
7. `"sort"`: `true` (renumbers by descending size, keeping labels attached, and prints the `T<old>->T<new>` mapping; skips saving when nothing changes).
8. `"check"`: `true` (optional `"margin": 0.1`, `"no_embed": false`, `"model": "<name>"`). Checks invariants, input alignment, `transform`, missing or duplicate labels (`zeroshot_label` counts as labeled), size inversions, and label swaps using centered cosine similarity when 2+ non-outlier topics are labeled (uncentered cosine when 1 is labeled). Top-level `"model"` also persists to `model/config.json` and `session.json` when the call saves. Exits `1` on errors, `0` on warnings.

```bash
bertopic apply - <<'EOF'
{
  "merge": [[8, 22]],
  "split": {"0": 2},
  "delete": [14],
  "update": {"extra_stop_words": ["dont", "cant"]},
  "labels": {"-1": "Outliers", "1": "Example Topic", "8": "Merged Topic"}
}
EOF
```

`apply` prints **only the diff**: merged topics (with post-`update` keywords, noting `label cleared` when a previous custom label was dropped), each new split child (post-`update` keywords, 1 representative doc, and 2 random samples), deleted IDs, closest remaining pairs (after structural edits), fresh outlier quantiles (only after `merge`, `split`, or `delete` when `-1` exists and both `outlier_threshold` and `check` were omitted), and remaining unlabeled IDs (when `check` is omitted; otherwise `check` lists them as a warning). Judge similarities against the printed median; they are geometric pointers, not coherence or quality scores.

## Round 3: Finish, verify, and export

Before finishing, check the keywords of merged, split, and small tail topics for leaked secondary themes, mixed subjects, or stray markup and numeric tokens (split, delete, or add to `extra_stop_words` when needed). In one `bertopic apply -` call, re-merge any unhelpful split's children (or fold a child into a matching topic and re-label it), set `outlier_threshold` if not yet applied, label remaining unlabeled topics, and pass `"sort": true, "check": true`. Do not start extra split rounds unless a clear error remains. If `check` prints `WARN:` lines (each includes both topics' keywords), fix any real swap, duplicate, or missing label with one small `bertopic apply -` call.

```bash
bertopic export output/model --assignments output/assignments.jsonl --id-col id --summary output/summary.md
```

`export` stages a copy of `model/`, reloads it to verify invariants, document count, and topic IDs (no separate Python reload check is needed), and swaps it into the destination (replacing stale files and leaving an existing destination untouched on failure; refuses destinations overlapping `model/` or equal to or containing the current working directory). It optionally writes `--assignments` (`.jsonl` or `.csv` with `id`, `topic`, `label`; `--id-col` requires `--assignments`, checks row count against predictions, and preserves JSONL ID types, so no separate Python validation script is needed) and `--summary` (Markdown overview and topic table; append brief refinement notes with `>>` in the same shell command if asked, without quoting unverified post-sort counts, writing a Python script to build the table, or reading `summary.md` back). Omit `--clean` to keep `.bertopic` for follow-up edits; pass `--clean` only when finished to delete the session folder after verification (it refuses if the current working directory, any output, or any user input file sits inside the session folder).

## Python API

Read [references/python.md](references/python.md) only for custom embedding backends, custom `UMAP` settings (`n_neighbors`, `n_components`, `min_dist`, `low_memory`), `min_samples` sweeps, other reducers or clusterers, `ngram_range`, stop-word files, `bm25_weighting` or `reduce_frequent_words`, `KeyBERTInspired`, `MaximalMarginalRelevance`, external LLM or `PartOfSpeech` representations, `c-tf-idf` or `distributions` outlier reduction, `approximate_distribution`, `hierarchical_topics`, `topics_over_time`, `topics_per_class`, `visualize_*`, zero-shot, guided, supervised, online, or multimodal modes, `safetensors` details, or Python pitfalls (`min_df=1`/`max_df=1.0`, `custom_labels_`, `CustomName`, `Topics` iteration, `Keywords.words`, read-only `history_`).
