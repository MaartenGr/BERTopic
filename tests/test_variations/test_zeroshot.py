import numpy as np
import pytest
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from bertopic import BERTopic
from bertopic.backend import BaseEmbedder
from bertopic.dimensionality import BaseDimensionalityReduction
from bertopic.representation import MultiModalRepresentation


def zeroshot_model(embedding_model, zeroshot_topic_list, zeroshot_min_similarity):
    """A zero-shot model with fast sub-models, since clustering is not what these tests check."""
    return BERTopic(
        embedding_model=embedding_model,
        umap_model=PCA(n_components=5, random_state=42),
        hdbscan_model=KMeans(n_clusters=10, random_state=42),
        zeroshot_topic_list=zeroshot_topic_list,
        zeroshot_min_similarity=zeroshot_min_similarity,
    )


def test_every_document_matching_a_zeroshot_topic(documents, document_embeddings, embedding_model):
    zeroshot_topic_list = ["religion", "cars", "electronics"]
    topic_model = zeroshot_model(embedding_model, zeroshot_topic_list, zeroshot_min_similarity=-1)
    topic_model.fit(documents, document_embeddings)

    assert set(topic_model.topic_labels_.values()) == set(zeroshot_topic_list)
    assert sum(topic_model.topic_sizes_.values()) == len(documents)


def test_unmatched_zeroshot_topic_keeps_the_others_named(documents, document_embeddings, embedding_model):
    zeroshot_topic_list = ["space exploration and nasa", "xyzzy quantum frobnicator glorp", "ice hockey"]
    topic_model = zeroshot_model(embedding_model, zeroshot_topic_list, zeroshot_min_similarity=0.35)
    topic_model.fit(documents, document_embeddings)

    # The middle label matches no document, which is what used to drop the label after it
    labels = set(topic_model.topic_labels_.values())
    assert "xyzzy quantum frobnicator glorp" not in labels
    assert {"space exploration and nasa", "ice hockey"} <= labels
    assert "" not in labels


@pytest.mark.parametrize("nr_topics", [4, "auto"])
def test_reduction_keeps_zeroshot_topics(nr_topics, documents, document_embeddings, embedding_model):
    zeroshot_topic_list = ["religion", "cars", "electronics"]
    topic_model = zeroshot_model(embedding_model, zeroshot_topic_list, zeroshot_min_similarity=0.3)
    topic_model.fit(documents, document_embeddings)
    nr_topics_before = len(topic_model.topic_sizes_)
    topic_model.reduce_topics(documents, nr_topics=nr_topics)

    # Only the clustered topics are merged, so the zero-shot topics keep their names
    assert len(topic_model.topic_sizes_) < nr_topics_before
    assert set(zeroshot_topic_list) <= set(topic_model.topic_labels_.values())


def test_reduction_keeps_zeroshot_topics_of_a_merged_model(
    kmeans_pca_topic_model, documents, document_embeddings, embedding_model
):
    zeroshot_topic_list = ["religion", "cars", "electronics"]
    topic_model = zeroshot_model(embedding_model, zeroshot_topic_list, zeroshot_min_similarity=0.3)
    topic_model.fit(documents, document_embeddings)

    # Merging adds the zero-shot topics after the first model's topics, so they no longer come first
    merged_model = BERTopic.merge_models([kmeans_pca_topic_model, topic_model], min_similarity=0.95)
    zeroshot_names = set(zeroshot_topic_list) & set(merged_model.topic_labels_.values())
    assert zeroshot_names, "the merge must add zero-shot topics"

    merged_model.reduce_topics(documents + documents, nr_topics=8)
    assert zeroshot_names <= set(merged_model.topic_labels_.values())


def test_reducing_to_the_zeroshot_topics_raises(documents, document_embeddings, embedding_model):
    topic_model = zeroshot_model(
        embedding_model, ["religion", "cars", "electronics"], zeroshot_min_similarity=0.3
    )
    topic_model.fit(documents, document_embeddings)
    with pytest.raises(ValueError, match="never merges"):
        topic_model.reduce_topics(documents, nr_topics=3)


def test_update_topics_keeps_zeroshot_names(documents, document_embeddings, embedding_model):
    zeroshot_topic_list = ["religion", "cars", "electronics"]
    topic_model = zeroshot_model(embedding_model, zeroshot_topic_list, zeroshot_min_similarity=0.3)
    topic_model.fit(documents, document_embeddings)

    # Custom topics that change the set of topics, here by making the first document an outlier
    topic_model.update_topics(documents, topics=[-1, *topic_model.topics_[1:]])
    assert set(zeroshot_topic_list) <= set(topic_model.topic_labels_.values())


class ConstantEmbedder(BaseEmbedder):
    """Stub embedder that maps every zero-shot label to the first basis vector."""

    def embed(self, documents, verbose=False):
        return np.array([[1.0, 0.0, 0.0] for _ in documents])


def test_zeroshot_keeps_media_across_matched_and_clustered_rows():
    """Zero-shot splits its corpus through one helper so images survive into captioning and media aspects."""
    images = [Image.new("RGB", (16, 16), "red") for _ in range(8)]
    embeddings = np.array([[1.0, 0.0, 0.0]] * 4 + [[0.0, 1.0, 0.0]] * 2 + [[0.0, 0.0, 1.0]] * 2)
    topic_model = BERTopic(
        embedding_model=ConstantEmbedder(),
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=KMeans(n_clusters=2, random_state=42),
        representation_model={
            "Media": MultiModalRepresentation(model=lambda items: ["red square"] * len(items))
        },
        zeroshot_topic_list=["red"],
        zeroshot_min_similarity=0.8,
    )

    topic_model.fit(images=images, embeddings=embeddings)
    topic_model._topics.check()

    assert "red" in set(topic_model.topic_labels_.values())
    assert len(topic_model.topic_sizes_) == 3
    for topic in topic_model._topics:
        assert any(word for word, _ in topic.representations["Main"].data)
        assert topic.representations["Media"].images


def test_zeroshot_accepts_list_y(documents, document_embeddings, embedding_model):
    """Target labels passed as a plain list slice cleanly when zero-shot splits the corpus."""
    topic_model = zeroshot_model(
        embedding_model, ["religion", "cars", "electronics"], zeroshot_min_similarity=0.3
    )
    labels = [index % 4 for index in range(len(documents))]

    topic_model.fit(documents, document_embeddings, y=labels)
    topic_model._topics.check()

    assert len(topic_model.topics_) == len(documents)


def test_zeroshot_when_no_document_matches():
    """When nothing matches a zero-shot topic, clustering still runs on the whole corpus with media kept."""
    images = [Image.new("RGB", (16, 16), "blue") for _ in range(6)]
    embeddings = np.array([[0.0, 1.0, 0.0]] * 3 + [[0.0, 0.0, 1.0]] * 3)
    topic_model = BERTopic(
        embedding_model=ConstantEmbedder(),
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=KMeans(n_clusters=2, random_state=42),
        representation_model={
            "Media": MultiModalRepresentation(model=lambda items: ["blue square"] * len(items))
        },
        zeroshot_topic_list=["red"],
        zeroshot_min_similarity=0.8,
    )

    topic_model.fit(images=images, embeddings=embeddings)
    topic_model._topics.check()

    assert len(topic_model.topics_) == len(images)
    assert not any(topic.zeroshot_label for topic in topic_model._topics)
    assert all(topic.representations["Media"].images for topic in topic_model._topics)


def test_zeroshot_predictions_do_not_depend_on_calculate_probabilities():
    documents = ["red square"] * 4 + ["green circle"] * 2 + ["blue line"] * 2
    embeddings = np.array([[1.0, 0.0, 0.1]] * 4 + [[0.0, 1.0, 0.1]] * 2 + [[0.0, 0.1, 1.0]] * 2)
    topic_model = BERTopic(
        embedding_model=ConstantEmbedder(),
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=KMeans(n_clusters=2, random_state=42),
        zeroshot_topic_list=["red"],
        zeroshot_min_similarity=0.8,
    ).fit(documents, embeddings)
    topics, probabilities = topic_model.transform(documents, embeddings)

    topic_model.calculate_probabilities = True
    full_topics, full_probabilities = topic_model.transform(documents, embeddings)

    assert full_probabilities.shape == (len(documents), 3)
    np.testing.assert_array_equal(topics, full_topics)
    np.testing.assert_allclose(probabilities, full_probabilities.max(axis=1))
    np.testing.assert_allclose(topic_model.probabilities_, probabilities)
