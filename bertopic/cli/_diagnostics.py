"""Inspection helpers and label checks for the BERTopic CLI.

The similarity values in this module are geometric pointers to help decide which
topics and labels to inspect by reading their documents. They are not topic
coherence or model-quality scores, and should not be optimized on their own.
"""

from collections import defaultdict
from itertools import pairwise
import statistics
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from bertopic._topics import Topic, Topics, TopicType


def _get_topic_embeddings(topics: Topics, topic_ids: list[int]) -> np.ndarray:
    """Stack the embedding vectors for `topic_ids` into a 2-D float32 array.

    Arguments:
        topics: Fitted topic collection.
        topic_ids: Topic IDs to stack, in row order.

    Returns:
        2-D float32 array of shape `(len(topic_ids), embedding_dim)`.
    """
    return np.asarray([topics[topic_id].embedding for topic_id in topic_ids], dtype=np.float32)


def format_topic_label(topic: Topic, nr_words: int = 4) -> str:
    """Return a topic's custom or zero-shot label, or its first non-empty main keywords.

    Arguments:
        topic: The topic to format.
        nr_words: Maximum number of main keywords to join when no label is set.

    Returns:
        A short human-readable label for display in CLI tables.
    """
    label = topic.custom_label or topic.zeroshot_label
    if label:
        return label
    main_representation = topic.representations.get("Main")
    if main_representation is None:
        return ""
    words = [word for word in main_representation.words if word][:nr_words]
    return ", ".join(words)


def count_inversions(topics: Topics) -> int:
    """Count adjacent normal-topic pairs where a higher ID has more documents.

    Outlier and zero-shot topics are excluded because `sort_topics` keeps them
    in their own positions ahead of normal topics.

    Arguments:
        topics: Fitted topic collection.

    Returns:
        Number of adjacent normal-topic pairs that are out of descending size order.
    """
    normal_sizes = [
        topics[topic_id].nr_documents
        for topic_id in topics.topic_ids(outliers=False)
        if topics[topic_id].topic_type == TopicType.NORMAL
    ]
    return sum(first_size < second_size for first_size, second_size in pairwise(normal_sizes))


def mean_centroid_similarity(topics: Topics, embeddings: np.ndarray) -> dict[int, float]:
    """Compute the mean cosine similarity from each topic's documents to its topic embedding.

    When at least two non-outlier topics exist, the mean of the non-outlier topic
    embeddings is subtracted from both the document and topic embeddings to remove
    the shared direction of narrow-cone encoders. A single non-outlier topic stays
    uncentered so its vector does not collapse to zero. Lower values highlight
    topics whose documents are more spread out in embedding space, which can be
    worth inspecting before deciding whether to split them. This is a cluster-spread
    signal, not a coherence or quality metric.

    Arguments:
        topics: Fitted topic collection.
        embeddings: Document embeddings aligned with `topics.predictions`.

    Returns:
        Mapping from non-outlier topic ID to mean cosine similarity, rounded to four decimals.
    """
    nr_documents = len(topics.predictions)
    if embeddings.ndim != 2 or embeddings.shape[0] != nr_documents:
        raise ValueError(f"Embeddings have shape {embeddings.shape}, expected {nr_documents} rows.")

    topic_ids = topics.topic_ids(outliers=False)
    if not topic_ids:
        return {}

    topic_embeddings = _get_topic_embeddings(topics, topic_ids)
    if embeddings.shape[1] != topic_embeddings.shape[1]:
        raise ValueError(
            f"Embedding width ({embeddings.shape[1]}) != topic embeddings ({topic_embeddings.shape[1]})."
        )

    # Group row indices once so each topic reads its own slice in a single pass
    rows_by_topic: dict[int, list[int]] = defaultdict(list)
    for row_index, topic_id in enumerate(topics.predictions):
        if topic_id != -1:
            rows_by_topic[topic_id].append(row_index)

    # Center on the mean topic embedding when at least two non-outlier topics exist
    mean_embedding = topic_embeddings.mean(axis=0) if len(topic_ids) >= 2 else None
    if mean_embedding is not None:
        topic_embeddings = topic_embeddings - mean_embedding

    # Compare each topic's document embeddings against its topic embedding
    mean_similarities: dict[int, float] = {}
    for index, topic_id in enumerate(topic_ids):
        member_indices = rows_by_topic[topic_id]
        if member_indices:
            member_embeddings = np.asarray(embeddings[member_indices], dtype=np.float32)
            if mean_embedding is not None:
                member_embeddings = member_embeddings - mean_embedding
            centroid = topic_embeddings[index : index + 1]
            similarities = cosine_similarity(member_embeddings, centroid)
            mean_similarities[topic_id] = round(float(np.mean(similarities)), 4)

    return mean_similarities


def diagnose_topics(topics: Topics, embeddings: np.ndarray | None = None, *, top: int = 8) -> dict[str, Any]:
    """Summarize topic sizes and surface similar or spread-out topics to inspect.

    Pairwise topic similarities are centered on the mean non-outlier topic
    embedding when at least three non-outlier topics exist (two topics stay
    uncentered because centering two vectors always yields cosine -1). Mean
    centroid similarities are centered when at least two exist.

    Arguments:
        topics: Fitted topic collection.
        embeddings: Optional document embeddings aligned with `topics.predictions`.
                    When omitted, mean centroid similarities are skipped.
        top: Maximum number of entries per ranked section.

    Returns:
        Dictionary with `overview`, `most_similar_pairs`, `pair_similarity_median`,
        `lowest_similarity`, `mean_similarities`, and `mean_similarity_median`.
    """
    limit = max(top, 0)
    topic_ids = topics.topic_ids(outliers=False)
    nr_documents = len(topics.predictions)
    outlier_topic = topics.get(-1)
    nr_outliers = outlier_topic.nr_documents if outlier_topic is not None else 0
    topic_sizes = [topics[topic_id].nr_documents for topic_id in topic_ids]

    # Collect corpus-level counts and size summary (excluding the outlier topic)
    overview = {
        "nr_documents": nr_documents,
        "nr_topics": len(topic_ids),
        "nr_outliers": nr_outliers,
        "outlier_pct": round(100 * nr_outliers / nr_documents, 2) if nr_documents else 0.0,
        "size_min": min(topic_sizes, default=0),
        "size_median": float(statistics.median(topic_sizes)) if topic_sizes else 0.0,
        "size_max": max(topic_sizes, default=0),
        "unlabeled": sum(
            not (topics[topic_id].custom_label or topics[topic_id].zeroshot_label) for topic_id in topic_ids
        ),
        "size_inversions": count_inversions(topics),
    }

    # Rank topic pairs by pairwise cosine similarity between topic embeddings
    most_similar_pairs: list[dict[str, Any]] = []
    pair_similarity_median: float | None = None
    if len(topic_ids) >= 2 and limit:
        topic_embeddings = _get_topic_embeddings(topics, topic_ids)
        # Center only for three or more topics because two centered vectors always have cosine -1
        if len(topic_ids) >= 3:
            topic_embeddings = topic_embeddings - topic_embeddings.mean(axis=0)
        similarity_matrix = cosine_similarity(topic_embeddings)
        row_indices, column_indices = np.triu_indices(len(topic_ids), k=1)
        pair_scores = similarity_matrix[row_indices, column_indices]
        pair_similarity_median = round(float(np.median(pair_scores)), 4)
        top_indices = np.argsort(pair_scores)[::-1][:limit]
        most_similar_pairs = [
            {
                "first_topic": topic_ids[int(row_indices[index])],
                "second_topic": topic_ids[int(column_indices[index])],
                "similarity": round(float(pair_scores[index]), 4),
            }
            for index in top_indices
        ]

    # Compute mean document-to-centroid similarity when embeddings are available
    mean_similarities = mean_centroid_similarity(topics, embeddings) if embeddings is not None else {}
    mean_similarity_median = (
        round(float(statistics.median(mean_similarities.values())), 4) if mean_similarities else None
    )

    # Skip singleton topics because a single document cannot be split
    splittable_ids = [
        topic_id
        for topic_id in topic_ids
        if topic_id in mean_similarities and topics[topic_id].nr_documents >= 2
    ]
    lowest_ids = sorted(splittable_ids, key=mean_similarities.__getitem__)[:limit]
    lowest_similarity = [
        {
            "id": topic_id,
            "count": topics[topic_id].nr_documents,
            "mean_similarity": mean_similarities[topic_id],
            "topic": format_topic_label(topics[topic_id]),
        }
        for topic_id in lowest_ids
    ]

    return {
        "overview": overview,
        "most_similar_pairs": most_similar_pairs,
        "pair_similarity_median": pair_similarity_median,
        "lowest_similarity": lowest_similarity,
        "mean_similarities": mean_similarities,
        "mean_similarity_median": mean_similarity_median,
    }


def check_topics(topics: Topics, *, embedding_model: Any = None, margin: float = 0.1) -> dict[str, Any]:
    """Check label completeness, duplicates, frequency order, and possible label swaps.

    Topics with either a `custom_label` or a `zeroshot_label` count as labeled,
    with `custom_label` taking precedence. When at least two non-outlier topics
    are labeled, label embeddings and topic embeddings are each centered on their
    own mean before computing cosine similarity. This removes the shared direction
    of narrow-cone encoders and the offset between prompt-free `embed_words` and
    prompted document embeddings, so one `margin` works across encoders. A single
    labeled topic stays uncentered so its vector does not collapse to zero.

    Arguments:
        topics: Fitted topic collection.
        embedding_model: Optional backend with `embed_words` used to compare each label
                         against every non-outlier topic embedding.
        margin: Minimum cosine-similarity lead another topic must have to flag a label.

    Returns:
        Dictionary with `missing_labels`, `duplicate_labels`, `size_inversions`,
        `flagged_labels`, and `centered`.
    """
    topic_ids = topics.topic_ids(outliers=False)
    labels_by_id = {
        topic_id: topics[topic_id].custom_label or topics[topic_id].zeroshot_label for topic_id in topic_ids
    }
    missing_labels = [topic_id for topic_id in topic_ids if not labels_by_id[topic_id]]
    labeled_ids = [topic_id for topic_id in topic_ids if labels_by_id[topic_id]]

    # Group labeled topics by label text to catch duplicates
    topics_by_label: dict[str, list[int]] = defaultdict(list)
    for topic_id in labeled_ids:
        topics_by_label[labels_by_id[topic_id]].append(topic_id)
    duplicate_labels = {label: ids for label, ids in topics_by_label.items() if len(ids) > 1}

    # Flag labels whose embedding is closer to a different topic by at least `margin`
    flagged_labels: list[dict[str, Any]] = []
    centered = False
    if embedding_model is not None and len(topic_ids) >= 2 and labeled_ids:
        from bertopic.backend import BaseEmbedder

        if type(embedding_model) is BaseEmbedder:
            raise ValueError("Pass a configured embedding model to check labels against topic embeddings.")

        topic_embeddings = _get_topic_embeddings(topics, topic_ids)
        label_texts = [labels_by_id[topic_id] for topic_id in labeled_ids]
        label_embeddings = np.asarray(
            embedding_model.embed_words(label_texts, verbose=False), dtype=np.float32
        )
        if label_embeddings.ndim != 2 or label_embeddings.shape[1] != topic_embeddings.shape[1]:
            width = label_embeddings.shape[1] if label_embeddings.ndim == 2 else label_embeddings.shape
            raise ValueError(
                f"Label embedding width ({width}) != topic embeddings ({topic_embeddings.shape[1]})."
            )

        # Center labels and topics independently when at least two labels are present
        if len(labeled_ids) >= 2:
            label_embeddings = label_embeddings - label_embeddings.mean(axis=0, keepdims=True)
            topic_embeddings = topic_embeddings - topic_embeddings.mean(axis=0, keepdims=True)
            centered = True

        similarities = cosine_similarity(label_embeddings, topic_embeddings)
        topic_to_column = {topic_id: index for index, topic_id in enumerate(topic_ids)}
        for row_index, topic_id in enumerate(labeled_ids):
            own_similarity = float(similarities[row_index, topic_to_column[topic_id]])
            best_column = int(np.argmax(similarities[row_index]))
            best_topic = topic_ids[best_column]
            best_similarity = float(similarities[row_index, best_column])
            if best_topic != topic_id and best_similarity - own_similarity >= margin:
                flagged_labels.append(
                    {
                        "topic": topic_id,
                        "label": label_texts[row_index],
                        "own_similarity": round(own_similarity, 4),
                        "best_topic": best_topic,
                        "best_similarity": round(best_similarity, 4),
                    }
                )

    return {
        "missing_labels": missing_labels,
        "duplicate_labels": duplicate_labels,
        "size_inversions": count_inversions(topics),
        "flagged_labels": flagged_labels,
        "centered": centered,
    }
