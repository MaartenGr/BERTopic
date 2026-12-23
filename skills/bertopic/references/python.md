# BERTopic Python Reference

Read this file when a task needs components, options, variations, or plots outside the `bertopic` CLI. Because `.bertopic/model` is a standard `safetensors` directory, you can move between Python and the CLI at any step.

## Load and save a CLI session model

Pass `embedding_model=BaseEmbedder()` to skip loading embedding weights when you do not need to embed new text. Look up custom labels by topic ID via `topic_model.topics[topic_id].custom_label` or `CustomName` in `get_topic_info()`, not by indexing `custom_labels_` (which starts at `-1` when outliers exist, and shifts when IDs have gaps). `set_topic_labels` writes `CustomName` and leaves `Name` and `topic_labels_` unchanged, so pass `custom_labels=True` in plots. Zero-shot topics store their label separately in `topic.zeroshot_label`, which the CLI also displays and counts as labeled in `show`, `apply` (`check`), and `export --summary`. Iterating `for topic in topic_model.topics` yields `Topic` objects rather than integer IDs (so indexing `topic_model.topics[topic]` raises `TypeError`); read `topic.id` and `topic.custom_label` directly, or iterate `topic_model.topics.topic_ids()`. On `Keywords` representations (such as `topic.representations["Main"]`), `.words` is `list[str]` and `.data` holds `(word, score)` tuples. `topic_model.history_` is read-only; edit methods such as `merge_topics`, `split_topics`, `delete_topics`, `update_topics`, `set_topic_labels`, and `sort_topics` append to it automatically.

```python
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder

topic_model = BERTopic.load(".bertopic/model", embedding_model=BaseEmbedder())
info = topic_model.get_topic_info()
label_for_0 = topic_model.topics[0].custom_label
labels_by_id = {topic.id: topic.custom_label for topic in topic_model.topics}
```

When saving edits back to `.bertopic/model`, keep `serialization="safetensors"` and `save_ctfidf=True`, and pass the `sentence-transformers` model name (or `False` for other backends). `safetensors` omits `umap_model`, `hdbscan_model`, `representation_model`, custom vectorizer callables, and `ClassTfidfTransformer` `seed_words`/`seed_multiplier`, and never saves the corpus; reloaded `transform` assigns topics by cosine similarity to topic embeddings, which is fast and handles split topics.

```python
topic_model.save(
    ".bertopic/model",
    serialization="safetensors",
    save_ctfidf=True,
    save_embedding_model="google/embeddinggemma-2",  # or False
)
```

## Custom embedding backends

The CLI's `--model` flag loads `sentence-transformers` models. For other backends (`OpenAIBackend`, `CohereBackend`, `FastEmbedBackend`, `Model2VecBackend`, `LangChainBackend`, a scikit-learn `Pipeline`, spaCy, Flair, Gensim, or a custom `BaseEmbedder`), compute and save `embeddings.npy` in Python, then pass `--embeddings embeddings.npy` to `bertopic prepare`. (For a scikit-learn `Pipeline`, call `pipeline.fit_transform(docs)` instead of `backend.embed_documents(docs)`.)

```python
import numpy as np

embeddings = np.asarray(backend.embed_documents(docs), dtype=np.float32)
np.save("embeddings.npy", embeddings)
```

Omit `--model` when the embeddings do not come from a `sentence-transformers` model, and pass `"check": true, "no_embed": true` to `bertopic apply`. To run `KeyBERTInspired` or `MaximalMarginalRelevance` with that backend, call `update_topics` in Python after loading the model with `embedding_model=backend`.

## Custom dimensionality reduction, clustering, and sweeps

To use custom `UMAP` settings (`n_neighbors`, `n_components`, `min_dist`, `low_memory=True` on very large corpora), `PCA`, `KMeans`, `AgglomerativeClustering`, `cuML` (`UMAP`/`HDBSCAN`), or any other scikit-learn-compatible reducer or clusterer and still curate with the CLI, fit in Python, save `.bertopic/model`, and write `.bertopic/session.json`.

```python
import json
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder

topic_model = BERTopic(
    embedding_model=BaseEmbedder(),
    umap_model=PCA(n_components=5, random_state=42),
    hdbscan_model=KMeans(n_clusters=20, random_state=42),
)
topic_model.fit_transform(docs, embeddings=embeddings)

session_dir = Path(".bertopic")
session_dir.mkdir(parents=True, exist_ok=True)
embedding_model_name = "google/embeddinggemma-2"  # or None for non-sentence-transformers backends
topic_model.save(
    str(session_dir / "model"),
    serialization="safetensors",
    save_ctfidf=True,
    save_embedding_model=embedding_model_name or False,
)
session_config = {
    "docs": str(Path("docs.jsonl").resolve()),
    "text_col": "text",
    "embedding_model": embedding_model_name,
    "embeddings": str(Path("embeddings.npy").resolve()),
    "nr_documents": len(docs),
}
(session_dir / "session.json").write_text(json.dumps(session_config, indent=2) + "\n", encoding="utf-8")
```

For custom `UMAP` settings, swap `umap_model` and `hdbscan_model` in the same snippet:

```python
from hdbscan import HDBSCAN
from umap import UMAP

umap_model = UMAP(
    n_neighbors=10, n_components=5, min_dist=0.0, metric="cosine", low_memory=True, random_state=42
)
hdbscan_model = HDBSCAN(min_cluster_size=15, min_samples=5, metric="euclidean", cluster_selection_method="eom")
```

`bertopic show`, `bertopic apply`, and `bertopic export` then work on `.bertopic` (`docs_stat` and `embeddings_stat` are optional). Clusterers without outliers have no `-1` topic, so `outlier_threshold` in `apply` reports `0 to reassign`; `delete` creates `-1` if you delete a topic.

To sweep several `min_samples` values on the CLI's cached UMAP projection without recomputing UMAP, loop over `.bertopic/reduced.npy`, then refit the chosen pair with `bertopic prepare --min-cluster-size <n> --min-samples <m>`:

```python
import numpy as np
from hdbscan import HDBSCAN

reduced = np.load(".bertopic/reduced.npy")
for min_samples in (1, 2, 5, 10):
    labels = HDBSCAN(min_cluster_size=20, min_samples=min_samples, metric="euclidean").fit_predict(reduced)
    nr_topics = len(set(labels) - {-1})
    nr_outliers = int((labels == -1).sum())
    print(f"min_samples={min_samples}: topics={nr_topics}, outliers={nr_outliers}")
```

## Vectorizer, stop-word files, and c-TF-IDF options

Use `update_topics` in Python for `ngram_range`, stop-word files, `bm25_weighting`, or `reduce_frequent_words`. Keep `min_df=1` and `max_df=1.0` on `CountVectorizer` (it runs on one joined string per topic, so `min_df=2` drops words unique to one topic) and cap vocabulary with `max_features`. Keep unigrams unless bigrams stay clean (short texts can produce repeated-word pairs), and enable `bm25_weighting` or `reduce_frequent_words` only when generic words dominate. Because `safetensors` does not save `seed_words` or `seed_multiplier`, pass them again when rebuilding `ClassTfidfTransformer` for a seeded model (or copy them from `topic_model.ctfidf_model` when editing an in-memory model).

```python
from pathlib import Path
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder
from bertopic.vectorizers import ClassTfidfTransformer

extra_words = [
    line.strip() for line in Path("stopwords.txt").read_text(encoding="utf-8").splitlines() if line.strip()
]
topic_model = BERTopic.load(".bertopic/model", embedding_model=BaseEmbedder())
vectorizer_model = CountVectorizer(
    ngram_range=(1, 2),
    stop_words=sorted({*ENGLISH_STOP_WORDS, *extra_words}),
    max_features=50_000,
)
ctfidf_model = ClassTfidfTransformer(bm25_weighting=True, reduce_frequent_words=True)
topic_model.update_topics(docs, vectorizer_model=vectorizer_model, ctfidf_model=ctfidf_model)
topic_model.save(
    ".bertopic/model",
    serialization="safetensors",
    save_ctfidf=True,
    save_embedding_model="google/embeddinggemma-2",  # match the session's model, or False
)
```

## Representation models

When an agent is in the loop, label topics directly with `"labels"` in `bertopic apply`. Use `KeyBERTInspired` or `MaximalMarginalRelevance` when you want embedding-reranked or more diverse keywords alongside `Main` (both are slow on CPU with `google/embeddinggemma-2`). Use BERTopic's other representation models (`OpenAI`, `Ollama`, `LiteLLM`, `LangChain`, `LlamaCPP`, `Cohere`, `TextGeneration`, `PartOfSpeech`, `ZeroShotClassification`, `MultiModalRepresentation`, or a custom `BaseRepresentation`) when the user wants a specific provider, structured JSON output (`json_schema=`), chained pipelines, or an automated batch run without an agent.

Pass a dict without `"Main"` to keep c-TF-IDF as `Main` and store each new representation as a named aspect. `update_topics` keeps `top_n_words` when omitted. Load the real `embedding_model` (instead of `BaseEmbedder()`) whenever a representation model embeds text, such as `KeyBERTInspired`, `MaximalMarginalRelevance`, or an LLM model with `diversity=` set; note that passing `"google/embeddinggemma-2"` as a string (or omitting `embedding_model` so `BERTopic.load` reads it from `config.json`) also loads its image and audio encoders.

```python
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance

embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"  # match the session's embedding model
topic_model = BERTopic.load(".bertopic/model", embedding_model=embedding_model_name)
topic_model.update_topics(
    docs,
    embeddings=embeddings,
    representation_model={
        "KeyBERT": KeyBERTInspired(),
        "MMR": MaximalMarginalRelevance(diversity=0.2),
    },
)
topic_model.save(
    ".bertopic/model",
    serialization="safetensors",
    save_ctfidf=True,
    save_embedding_model=embedding_model_name,
)
```

For representation models that do not embed text, keep `embedding_model=BaseEmbedder()`:

```python
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder
from bertopic.representation import Ollama, PartOfSpeech

topic_model = BERTopic.load(".bertopic/model", embedding_model=BaseEmbedder())
topic_model.update_topics(
    docs,
    embeddings=embeddings,
    representation_model={
        "POS": PartOfSpeech("en_core_web_sm"),
        "LLM": Ollama(model="<model>"),
    },
)
topic_model.save(
    ".bertopic/model",
    serialization="safetensors",
    save_ctfidf=True,
    save_embedding_model="google/embeddinggemma-2",
)
```

After saving, `bertopic show --aspect LLM`, `bertopic show <id>`, and `bertopic export --summary` display `Keywords`, `Label`, `StructuredJSON` (preserving JSON keys), and `Media` (captions) representations. Run representation models after your last structural edit because `safetensors` does not save the `representation_model` object.

## Other outlier strategies

The CLI matches outlier embeddings with centered cosine similarity when 2+ non-outlier topics exist (uncentered when 1 exists). For uncentered `strategy="embeddings"`, `c-tf-idf`, or `distributions`, run `reduce_outliers` and `update_topics` in Python, then save back to `.bertopic/model`:

```python
new_topics = topic_model.reduce_outliers(docs, topic_model.topics_, strategy="c-tf-idf", threshold=0.1)
topic_model.update_topics(docs, topics=new_topics, embeddings=embeddings)
```

## Distributions, hierarchy, time, and classes

Keep `calculate_probabilities=False` on large corpora because full HDBSCAN probability matrices are slow; use `approximate_distribution` for per-document topic mixtures. `safetensors` stores the fitted topic assignments, so `topics_over_time` does not need `topics=` when `docs` matches the fitted corpus in order. String timestamps are parsed as datetimes, so pre-bin into ISO date strings such as `"2016-01-01"` rather than `"2016-Q1"` (which fails under the polars output backend).

```python
topic_distr, _ = topic_model.approximate_distribution(docs, window=8, stride=4)
hierarchical_topics = topic_model.hierarchical_topics(docs)
print(topic_model.get_topic_tree(hierarchical_topics))
topics_over_time = topic_model.topics_over_time(docs, timestamps)  # ISO dates, e.g. "2016-01-01"
topics_per_class = topic_model.topics_per_class(docs, classes)
```

## Visualizations

Pass `custom_labels=True` to show custom labels. Cache a 2D UMAP projection for document plots, and set `hide_document_hover=True` on large corpora.

```python
from umap import UMAP

topic_model.visualize_topics(custom_labels=True).write_html("topics.html")
topic_model.visualize_hierarchy(hierarchical_topics=hierarchical_topics, custom_labels=True).write_html(
    "hierarchy.html"
)
reduced_2d = UMAP(n_neighbors=10, n_components=2, min_dist=0.0, metric="cosine", random_state=42).fit_transform(
    embeddings
)
topic_model.visualize_documents(
    docs, reduced_embeddings=reduced_2d, custom_labels=True, hide_document_hover=True
).write_html("docs.html")
```

## Other modeling modes

Use `BERTopic(...)` in Python directly for these modes:

- **Zero-shot:** `BERTopic(zeroshot_topic_list=[...], zeroshot_min_similarity=0.7)`
- **Guided:** `BERTopic(seed_topic_list=[[...], [...]])`
- **Supervised or semi-supervised:** `topic_model.fit_transform(docs, y=labels)` (use `-1` for unlabeled rows)
- **Online / streaming:** `topic_model.partial_fit(batch)` with `OnlineCountVectorizer` and incremental reducer/clusterer
- **Multimodal:** `topic_model.fit_transform(docs, images=..., audio=..., video=..., code=...)` with `embedding_model="google/embeddinggemma-2"` (passing the string loads the multimodal encoders; omitting it loads text-only)
