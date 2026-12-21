"""Zero-Shot Topic Modeling Variation for BERTopic.
See: https://maartengr.github.io/BERTopic/getting_started/zeroshot/zeroshot.html.
"""

from collections import Counter
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from bertopic._topics import Topics
from bertopic._corpus import Corpus
from bertopic._utils import MyLogger
from bertopic.cluster import BaseCluster

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bertopic import BERTopic

logger = MyLogger()
logger.configure("WARNING")


def zeroshot_tm(
    topic_model: "BERTopic", corpus: Corpus
) -> tuple[Corpus, tuple[dict[int, int], list[str]] | None]:
    """Find documents that could be assigned to either one of the topics in topic_model.zeroshot_topic_list.

    We transform the topics in `topic_model.zeroshot_topic_list` to embeddings and
    compare them through cosine similarity with the document embeddings.
    If they pass the `topic_model.zeroshot_min_similarity` threshold, they are assigned.

    Arguments:
        topic_model: The BERTopic instance
        corpus: The documents and their embeddings

    Returns:
        cluster_corpus: Rows left to be clustered
        zeroshot_assignments: `(assigned_topics, zeroshot_labels)` mapping matched row indices to
            frequency-ranked topic IDs, or `None` when no row matched a zero-shot topic
    """
    if not topic_model._is_zeroshot():
        return corpus, None

    logger.info(
        "Zeroshot Step 1 - Finding documents that could be assigned to either one of the zero-shot topics"
    )

    # Similarity between document and zero-shot topic embeddings
    zeroshot_embeddings = topic_model.embedding_model.embed_words(topic_model.zeroshot_topic_list)
    cosine_similarities = cosine_similarity(corpus.embeddings, zeroshot_embeddings)
    assignment = np.argmax(cosine_similarities, 1)
    assignment_vals = np.max(cosine_similarities, 1)
    assigned_ids = [
        index for index, value in enumerate(assignment_vals) if value >= topic_model.zeroshot_min_similarity
    ]
    non_assigned_ids = [
        index for index, value in enumerate(assignment_vals) if value < topic_model.zeroshot_min_similarity
    ]

    # Rank matched zero-shot topics by descending frequency so ID 0 is the largest
    zeroshot_assignments = None
    if assigned_ids:
        counts = Counter(assignment[assigned_ids].tolist())
        matched = sorted(counts, key=lambda index: (-counts[index], index))
        topic_ids = {label_index: topic_id for topic_id, label_index in enumerate(matched)}
        zeroshot_labels = [topic_model.zeroshot_topic_list[index] for index in matched]
        assigned_topics = {row: topic_ids[int(assignment[row])] for row in assigned_ids}
        zeroshot_assignments = (assigned_topics, zeroshot_labels)

    # Slice the unassigned rows through Corpus so every per-row channel survives
    cluster_corpus = corpus.get_corpus_by_indices(non_assigned_ids)
    if non_assigned_ids:
        cluster_corpus.umap_embeddings = topic_model.umap_model.transform(cluster_corpus.embeddings)

    logger.info("Zeroshot Step 1 - Completed \u2713")
    return cluster_corpus, zeroshot_assignments


def combine_zeroshot_topics(
    topic_model: "BERTopic",
    cluster_corpus: Corpus,
    zeroshot_assignments: tuple[dict[int, int], list[str]] | None,
) -> None:
    """Combine the zero-shot topics with the clustered topics into `topic_model._topics`.

    The zero-shot topics sit between the outlier topic (when present) and the clustered topics,
    sorted by descending frequency, while the full corpus stays intact across all rows.

    Arguments:
        topic_model: The BERTopic instance
        cluster_corpus: The subset of the corpus that was clustered
        zeroshot_assignments: `(assigned_topics, zeroshot_labels)` from `zeroshot_tm`
    """
    if zeroshot_assignments is None:
        return

    logger.info(
        "Zeroshot Step 2 - Combining topics from zero-shot topic modeling with topics from clustering..."
    )
    assigned_topics, zeroshot_labels = zeroshot_assignments
    nr_zeroshot = len(zeroshot_labels)

    # Place zero-shot topics at 0..nr_zeroshot-1 and shift non-outlier clustered topics after them
    combined_topics = [0] * (len(assigned_topics) + len(cluster_corpus))
    for row_index, topic in assigned_topics.items():
        combined_topics[row_index] = topic
    if len(cluster_corpus) > 0:
        for row_index, topic in zip(cluster_corpus.original_indices, topic_model._topics.predictions):
            combined_topics[int(row_index)] = topic + nr_zeroshot if topic != -1 else -1

    topic_model._topics = Topics().initialize(combined_topics, zeroshot_labels).sort_by_frequency()
    logger.info("Zeroshot Step 2 - Completed \u2713")


def update_probabilities(
    topic_model: "BERTopic",
    corpus: Corpus,
    zeroshot_assignments: tuple[dict[int, int], list[str]] | None,
) -> None:
    """Update probabilities in the case of zero-shot topics.

    Arguments:
        topic_model: The BERTopic instance
        corpus: The full input corpus with embeddings
        zeroshot_assignments: Zero-shot assignments from `zeroshot_tm`, or `None`
    """
    # In the case of zero-shot topics, probability comes from cosine similarity,
    # and the HDBSCAN model is removed
    if zeroshot_assignments is not None:
        topic_model.hdbscan_model = BaseCluster()
        sim_matrix = cosine_similarity(corpus.embeddings, topic_model._topics.embeddings)
        topic_model._topics.probabilities = (
            sim_matrix if topic_model.calculate_probabilities else np.max(sim_matrix, axis=1)
        )
