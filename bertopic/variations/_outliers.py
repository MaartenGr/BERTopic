"""Outlier reduction variation for BERTopic.
See: https://maartengr.github.io/BERTopic/getting_started/outlier_reduction/outlier_reduction.html.
"""

import numpy as np
from typing import Any
from sklearn.metrics.pairwise import cosine_similarity
from typing import TYPE_CHECKING

from bertopic._corpus import Corpus
from bertopic._utils import check_vectorizer_is_fitted
from bertopic.backend import BaseEmbedder

if TYPE_CHECKING:
    from bertopic import BERTopic


def match_outlier_embeddings(
    topic_model: "BERTopic", outlier_embeddings: np.ndarray, *, center: bool = False
) -> tuple[list[int], np.ndarray]:
    """Match each outlier embedding to its closest non-outlier topic by cosine similarity.

    When `center=True` and at least two non-outlier topics exist, the mean of the
    non-outlier topic embeddings is subtracted from both the outlier and topic
    embeddings before computing cosine similarity. This removes the shared direction
    of narrow-cone encoders so generic near-mean documents do not outrank closer
    topic matches. A single non-outlier topic stays uncentered so its vector does
    not collapse to zero.

    Arguments:
        topic_model: A fitted BERTopic instance with at least one non-outlier topic.
        outlier_embeddings: A 2-D array of embeddings for the outlier documents.
        center: Whether to subtract the mean non-outlier topic embedding before
                computing cosine similarity (applied when at least two exist).

    Returns:
        A tuple of `(best_topics, best_scores)` giving the closest topic ID and
        its cosine similarity for each row in `outlier_embeddings`.
    """
    topic_ids = topic_model._topics.topic_ids(outliers=False)
    if not topic_ids:
        raise ValueError("No non-outlier topics to assign outliers to.")
    topic_embeddings = np.asarray([topic_model._topics[topic_id].embedding for topic_id in topic_ids])
    if center and len(topic_ids) >= 2:
        # Keep the mean 1-D so 1-D caller inputs are not broadcast to 2-D before validation
        mean_embedding = topic_embeddings.mean(axis=0)
        outlier_embeddings = np.asarray(outlier_embeddings) - mean_embedding
        topic_embeddings = topic_embeddings - mean_embedding
    similarity = cosine_similarity(outlier_embeddings, topic_embeddings)
    best_columns = np.argmax(similarity, axis=1)
    best_scores = similarity[np.arange(len(similarity)), best_columns]
    return [topic_ids[int(column)] for column in best_columns], best_scores


def reduce_outliers(
    topic_model: "BERTopic",
    documents: list[str],
    topics: list[int],
    images: list | None = None,
    strategy: str = "distributions",
    probabilities: np.ndarray = None,
    threshold: float = 0,
    embeddings: np.ndarray = None,
    distributions_params: dict[str, Any] = {},
    *,
    audio: list | None = None,
    video: list | None = None,
    code: list[str] | None = None,
) -> list[int]:
    """Reduce outliers by merging them with their nearest topic according
    to one of several strategies.

    When using HDBSCAN, DBSCAN, or OPTICS, a number of outlier documents might be created
    that do not fall within any of the created topics. These are labeled as -1.
    This function allows the user to match outlier documents with their nearest topic
    using one of the following strategies using the `strategy` parameter:
        * "probabilities"
            This uses the soft-clustering as performed by HDBSCAN to find the
            best matching topic for each outlier document. To use this, make
            sure to calculate the `probabilities` beforehand by instantiating
            BERTopic with `calculate_probabilities=True`.
        * "distributions"
            Use the topic distributions, as calculated with `.approximate_distribution`
            to find the most frequent topic in each outlier document. You can use the
            `distributions_params` variable to tweak the parameters of
            `.approximate_distribution`.
        * "c-tf-idf"
            Calculate the c-TF-IDF representation for each outlier document and
            find the best matching c-TF-IDF topic representation using
            cosine similarity.
        * "embeddings"
            Using the embeddings of each outlier documents, find the best
            matching topic embedding using cosine similarity.

    Arguments:
        topic_model: The BERTopic instance
        documents: A list of documents for which we reduce or remove the outliers.
        topics: The topics that correspond to the documents
        images: A list of paths to the images used when calling either
                `fit` or `fit_transform`
        audio: A list of paths to the audio used when calling either
                `fit` or `fit_transform`
        video: A list of paths to the video used when calling either
                `fit` or `fit_transform`
        code: A list of source code snippets used when calling either
                `fit` or `fit_transform`
        strategy: The strategy used for reducing outliers.
                Options:
                    * "probabilities"
                        This uses the soft-clustering as performed by HDBSCAN
                        to find the best matching topic for each outlier document.

                    * "distributions"
                        Use the topic distributions, as calculated with `.approximate_distribution`
                        to find the most frequent topic in each outlier document.

                    * "c-tf-idf"
                        Calculate the c-TF-IDF representation for outlier documents and
                        find the best matching c-TF-IDF topic representation.

                    * "embeddings"
                        Calculate the embeddings for outlier documents and
                        find the best matching topic embedding.
        probabilities: Probabilities generated by HDBSCAN for each document when using the strategy `"probabilities"`.
        threshold: The threshold for assigning topics to outlier documents. This value
                    represents the minimum probability when `strategy="probabilities"`.
                    For all other strategies, it represents the minimum similarity.
        embeddings: The pre-computed embeddings to be used when `strategy="embeddings"`.
                    If this is None, then it will compute the embeddings for the outlier documents.
        distributions_params: The parameters used in `.approximate_distribution` when using
                                the strategy `"distributions"`.

    Returns:
        new_topics: The updated topics

    Usage:

    The default settings uses the `"distributions"` strategy:

    ```python
    new_topics = topic_model.reduce_outliers(docs, topics)
    ```

    When you use the `"probabilities"` strategy, make sure to also pass the probabilities
    as generated through HDBSCAN:

    ```python
    from bertopic import BERTopic
    topic_model = BERTopic(calculate_probabilities=True)
    topics, probs = topic_model.fit_transform(docs)

    new_topics = topic_model.reduce_outliers(docs, topics, probabilities=probs, strategy="probabilities")
    ```
    """
    if not topic_model._outliers:
        raise ValueError("No outliers to reduce.")

    if any(media is not None for media in (images, audio, video, code)):
        strategy = "embeddings"

    # Check correct use of parameters
    if strategy.lower() == "probabilities" and probabilities is None:
        raise ValueError("Make sure to pass in `probabilities` in order to use the probabilities strategy")

    # Every strategy scores the topics other than the outlier topic, one column each, in topic ID order
    topic_ids = topic_model._topics.topic_ids(outliers=False)
    if not topic_ids:
        raise ValueError("No non-outlier topics to assign outliers to.")

    # Reduce outliers by extracting most likely topics through the topic-term probability matrix,
    # leaving out the outlier column
    if strategy.lower() == "probabilities":
        new_topics = [
            topic_ids[np.argmax(prob)] if np.max(prob) >= threshold and topic == -1 else topic
            for topic, prob in zip(topics, np.asarray(probabilities)[:, topic_model._outliers :])
        ]

    # Reduce outliers by extracting most frequent topics through calculating of Topic Distributions
    elif strategy.lower() == "distributions":
        outlier_ids = [index for index, topic in enumerate(topics) if topic == -1]
        outlier_docs = [documents[index] for index in outlier_ids]
        topic_distr, _ = topic_model.approximate_distribution(
            outlier_docs, min_similarity=threshold, **distributions_params
        )
        outlier_topics = iter([topic_ids[np.argmax(prob)] if sum(prob) > 0 else -1 for prob in topic_distr])
        new_topics = [topic if topic != -1 else next(outlier_topics) for topic in topics]

    # Reduce outliers by finding the most similar c-TF-IDF representations
    elif strategy.lower() == "c-tf-idf":
        check_vectorizer_is_fitted(topic_model)
        outlier_ids = [index for index, topic in enumerate(topics) if topic == -1]
        outlier_docs = [documents[index] for index in outlier_ids]

        # Calculate c-TF-IDF of outlier documents with all topics
        bow_doc = topic_model.vectorizer_model.transform(outlier_docs)
        c_tf_idf_doc = topic_model.ctfidf_model.transform(bow_doc)
        similarity = cosine_similarity(c_tf_idf_doc, topic_model.c_tf_idf_[topic_model._outliers :])

        # Update topics
        similarity[similarity < threshold] = 0
        outlier_topics = iter([topic_ids[np.argmax(sim)] if sum(sim) > 0 else -1 for sim in similarity])
        new_topics = [topic if topic != -1 else next(outlier_topics) for topic in topics]

    # Reduce outliers by finding the most similar topic embeddings
    elif strategy.lower() == "embeddings":
        if embeddings is None and (
            topic_model.embedding_model is None or type(topic_model.embedding_model) is BaseEmbedder
        ):
            raise ValueError(
                "To use this strategy, you will need to pass a model to `embedding_model` "
                "when instantiating BERTopic."
            )
        outlier_ids = [index for index, topic in enumerate(topics) if topic == -1]

        # Extract or calculate embeddings for the outlier rows, whatever modality they are
        if embeddings is not None:
            outlier_embeddings = np.array([embeddings[index] for index in outlier_ids])
        else:
            corpus = Corpus.from_inputs(documents, images=images, audio=audio, video=video, code=code)
            outlier_embeddings = topic_model._embed_corpus(corpus.get_corpus_by_indices(outlier_ids))
        # Update topics
        best_topics, best_scores = match_outlier_embeddings(topic_model, outlier_embeddings)
        outlier_topics = iter(
            topic_id if score >= threshold and score > 0 else -1
            for topic_id, score in zip(best_topics, best_scores)
        )
        new_topics = [topic if topic != -1 else next(outlier_topics) for topic in topics]

    return new_topics
