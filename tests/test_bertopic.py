import copy
import inspect
import re
import numpy as np
import pytest
from bertopic import BERTopic
from bertopic._save_utils import generate_readme
from bertopic.backend import MultiModalBackend
from bertopic.cluster import BaseCluster
from bertopic.dimensionality import BaseDimensionalityReduction
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import pandas as pd

from tests.conftest import ALL_MODEL_FIXTURES


@pytest.mark.parametrize("model", ALL_MODEL_FIXTURES)
def test_full_model(model, documents, request):
    """Tests the entire pipeline in one go. This serves as a sanity check to see if the default
    settings result in a good separation of topics.

    NOTE: This does not cover all cases but merely combines it all together
    """
    topic_model = copy.deepcopy(request.getfixturevalue(model))
    if model == "base_topic_model":
        topic_model.save(
            "model_dir",
            serialization="pytorch",
            save_ctfidf=True,
            save_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        )
        topic_model = BERTopic.load("model_dir")

    if model == "cuml_base_topic_model":
        assert "cuml" in str(type(topic_model.umap_model)).lower()
        assert "cuml" in str(type(topic_model.hdbscan_model)).lower()

    topics = topic_model.topics_

    for topic in set(topics):
        words = topic_model.get_topic(topic)[:10]
        assert len(words) == 10

    for topic in topic_model.get_topic_freq()["Topic"]:
        words = topic_model.get_topic(topic)[:10]
        assert len(words) == 10

    assert len(topic_model.get_topic_freq()) > 2
    assert len(topic_model.get_topics()) == len(topic_model.get_topic_freq())

    # Test extraction of document info
    document_info = topic_model.get_document_info(documents)
    assert len(document_info) == len(documents)

    # Test transform
    doc = "This is a new document to predict."
    topics_test, _probs_test = topic_model.transform([doc, doc])

    assert len(topics_test) == 2

    # Test zero-shot topic modeling
    if topic_model._is_zeroshot():
        if topic_model._outliers:
            assert set(topic_model.topic_labels_.keys()) == set(range(-1, len(topic_model.topic_labels_) - 1))
        else:
            assert set(topic_model.topic_labels_.keys()) == set(range(len(topic_model.topic_labels_)))

    # Test topics over time
    timestamps = [i % 10 for i in range(len(documents))]
    topics_over_time = topic_model.topics_over_time(documents, timestamps)

    assert topics_over_time["Frequency"].sum() == len(documents)
    assert topics_over_time["Topic"].nunique() == len(set(topics))

    # Test hierarchical topics
    topic_model.hierarchical_topics(documents)

    assert len(topic_model.hierarchy_) > 0
    assert topic_model.hierarchy_["Parent_ID"].astype(int).min() > max(topics)

    # Test creation of topic tree
    tree = topic_model.get_topic_tree(tight_layout=False)
    assert isinstance(tree, str)
    assert len(tree) > 10

    # Test find topic
    similar_topics, similarity = topic_model.find_topics("query", top_n=2)
    assert len(similar_topics) == 2
    assert len(similarity) == 2
    assert max(similarity) <= 1

    # Test topic reduction
    nr_topics = len(set(topics))
    nr_topics = 2 if nr_topics < 2 else nr_topics
    topic_model.reduce_topics(documents, nr_topics=nr_topics)

    assert len(topic_model.get_topic_freq()) == nr_topics
    assert len(topic_model.topics_) == len(topics)

    # Test update topics
    topic = topic_model.get_topic(1)[:10]
    vectorizer_model = topic_model.vectorizer_model
    topic_model.update_topics(documents, n_gram_range=(2, 2))

    updated_topic = topic_model.get_topic(1)[:10]

    topic_model.update_topics(documents, vectorizer_model=vectorizer_model)
    original_topic = topic_model.get_topic(1)[:10]

    assert topic != updated_topic
    assert topic == original_topic

    # Test updating topic labels
    topic_labels = topic_model.generate_topic_labels(
        nr_words=3, topic_prefix=False, word_length=10, separator=", "
    )
    assert len(topic_labels) == len(set(topic_model.topics_))

    # Test setting topic labels
    topic_model.set_topic_labels(topic_labels)
    assert topic_model.custom_labels_ == topic_labels

    # Test merging topics
    freq = topic_model.get_topic_freq(0)
    topics_to_merge = [0, 1]
    topic_model.merge_topics(documents, topics_to_merge)
    assert freq < topic_model.get_topic_freq(0)

    # Test reduction of outliers
    if -1 in topics:
        new_topics = topic_model.reduce_outliers(documents, topics, threshold=0.0)
        nr_outliers_topic_model = sum([1 for topic in topic_model.topics_ if topic == -1])
        nr_outliers_new_topics = sum([1 for topic in new_topics if topic == -1])

        if topic_model._outliers == 1:
            assert nr_outliers_topic_model > nr_outliers_new_topics

    # Combine models
    topic_model1 = BERTopic.load("model_dir")
    merged_model = BERTopic.merge_models([topic_model, topic_model1])

    assert len(merged_model.get_topic_info()) > len(topic_model.get_topic_info())


def test_refit_starts_from_fresh_topics(documents, document_embeddings):
    topic_model = BERTopic(
        umap_model=PCA(n_components=5, random_state=42), hdbscan_model=KMeans(n_clusters=8, random_state=42)
    )
    topic_model.fit(documents[:500], document_embeddings[:500])
    topic_model.fit(documents[500:], document_embeddings[500:])

    # The second fit's clusters map to its own topics, not through the first fit's renumbering
    predicted, _ = topic_model.transform(documents[500:], document_embeddings[500:])
    assert list(predicted) == topic_model.topics_


def test_refit_with_fewer_topics(documents, document_embeddings):
    # BaseCluster takes the topics as given: six in the first fit, three in the second
    topic_model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    topic_model.fit(documents, document_embeddings, y=[index % 6 for index in range(len(documents))])
    topic_model.fit(documents[:300], document_embeddings[:300], y=[index % 3 for index in range(300)])
    assert sorted(topic_model.topic_sizes_) == [0, 1, 2]


def test_update_topics_with_numpy_topic_ids(kmeans_pca_topic_model, documents):
    # Custom topics as reduce_outliers returns them, here with an outlier added
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    topics = [np.int64(-1)] + [np.int64(topic) for topic in topic_model.topics_[1:]]
    topic_model.update_topics(documents, topics=topics)
    assert all(type(topic_id) is int for topic_id in topic_model.topic_labels_)


def test_transform_one_document_with_a_1d_embedding(kmeans_pca_topic_model, documents, document_embeddings):
    topics, _ = kmeans_pca_topic_model.transform(documents[0], document_embeddings[0])
    assert len(topics) == 1


def test_load_with_an_embedding_model_skips_the_saved_one(base_topic_model, tmp_path, monkeypatch):
    base_topic_model.save(
        tmp_path, serialization="safetensors", save_embedding_model="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Record any attempt to build the saved model, raising as an unreachable Hub would
    attempts = []

    def unreachable_hub(name, *args, **kwargs):
        attempts.append(name)
        raise OSError("no connection")

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", unreachable_hub)
    loaded_model = BERTopic.load(tmp_path, embedding_model=base_topic_model.embedding_model)

    assert attempts == []
    assert loaded_model.embedding_model is base_topic_model.embedding_model


# Each method reads the documents' words, which a merged model has no fitted vectorizer for
NEEDS_A_FITTED_VECTORIZER = {
    "hierarchy": lambda model, docs: model.hierarchical_topics(docs),
    "over time": lambda model, docs: model.topics_over_time(docs, [index % 10 for index in range(len(docs))]),
    "per class": lambda model, docs: model.topics_per_class(docs, [index % 3 for index in range(len(docs))]),
    "distribution": lambda model, docs: model.approximate_distribution(docs),
    "c-tf-idf outliers": lambda model, docs: model.reduce_outliers(docs, model.topics_, strategy="c-tf-idf"),
}


@pytest.mark.parametrize("method", NEEDS_A_FITTED_VECTORIZER.values(), ids=NEEDS_A_FITTED_VECTORIZER.keys())
def test_merged_model_asks_for_update_topics(method, kmeans_pca_topic_model, custom_topic_model, documents):
    merged_model = BERTopic.merge_models([kmeans_pca_topic_model, custom_topic_model])
    with pytest.raises(ValueError, match="update_topics"):
        method(merged_model, documents + documents)


def test_merged_model_works_after_update_topics(kmeans_pca_topic_model, custom_topic_model, documents):
    merged_model = BERTopic.merge_models([kmeans_pca_topic_model, custom_topic_model])
    merged_model.update_topics(documents + documents)
    assert len(merged_model.hierarchical_topics(documents + documents)) > 0


def test_merged_model_works_with_topic_embeddings(documents, document_embeddings, embedding_model):
    # Models fitted on different documents count words over different vocabularies
    models = [
        BERTopic(
            embedding_model=embedding_model,
            umap_model=PCA(n_components=5, random_state=42),
            hdbscan_model=KMeans(n_clusters=6, random_state=42),
        ).fit(documents[part], document_embeddings[part])
        for part in (slice(0, 500), slice(500, None))
    ]
    merged_model = BERTopic.merge_models(models, min_similarity=0.9)
    assert len(merged_model.topic_sizes_) > len(models[0].topic_sizes_), "the second model must add topics"

    merged_model.visualize_topics()
    distribution, _ = merged_model.approximate_distribution(documents[:5], use_embedding_model=True)
    assert distribution.shape[0] == 5


@pytest.mark.parametrize(
    "method",
    [
        lambda model, docs: model.topics_over_time(docs, [index % 5 for index in range(len(docs))]),
        lambda model, docs: model.topics_per_class(docs, [index % 3 for index in range(len(docs))]),
        lambda model, docs: model.hierarchical_topics(docs),
    ],
    ids=["topics_over_time", "topics_per_class", "hierarchical_topics"],
)
def test_documents_as_a_pandas_series(method, kmeans_pca_topic_model, documents):
    # 0.17 took a pandas Series of documents wherever it took a list
    method(copy.deepcopy(kmeans_pca_topic_model), pd.Series(documents))


def test_partial_fit_with_a_pandas_series(online_topic_model, documents, document_embeddings):
    topic_model = copy.deepcopy(online_topic_model)
    topic_model.partial_fit(pd.Series(documents[:200]), document_embeddings[:200])
    assert len(topic_model.topics_) == len(documents) + 200


def test_documents_as_a_dataframe_are_refused(kmeans_pca_topic_model, documents):
    # As in 0.17, a dataframe of documents gets a clear error rather than its column names read as documents
    df = pd.DataFrame({"Document": documents})
    with pytest.raises(TypeError, match="not a dataframe"):
        kmeans_pca_topic_model.topics_over_time(df, [index % 5 for index in range(len(documents))])
    with pytest.raises(TypeError, match="not a dataframe"):
        kmeans_pca_topic_model.topics_per_class(df, [index % 3 for index in range(len(documents))])


# 0.17.4's positional parameters, which keep their places in 1.0
POSITIONAL_0_17 = {
    BERTopic.fit: "documents embeddings images y",
    BERTopic.fit_transform: "documents embeddings images y",
    BERTopic.transform: "documents embeddings images",
    BERTopic.update_topics: "docs images topics top_n_words n_gram_range vectorizer_model ctfidf_model "
    "representation_model",
    BERTopic.merge_topics: "docs topics_to_merge images",
    BERTopic.reduce_topics: "docs nr_topics images use_ctfidf",
    BERTopic.reduce_outliers: "documents topics images strategy probabilities threshold embeddings "
    "distributions_params",
    MultiModalBackend.__init__: "embedding_model image_model batch_size",
}


@pytest.mark.parametrize("method", POSITIONAL_0_17, ids=lambda method: method.__qualname__)
def test_positional_parameters_keep_their_0_17_places(method):
    # Parameters added since 0.17 are keyword-only, so a positional call written for 0.17 binds as it did
    positional = POSITIONAL_0_17[method].split()
    parameters = inspect.signature(method, follow_wrapped=False).parameters.values()
    names = [parameter.name for parameter in parameters if parameter.kind == parameter.POSITIONAL_OR_KEYWORD]
    assert names[1 : len(positional) + 1] == positional


def test_the_model_card_shows_each_topics_own_size(base_topic_model):
    """Each row of the topic table on the Hub shows the size of its own topic, the outlier topic's included."""
    card = generate_readme(base_topic_model, "user/model")

    rows = [row.split("|") for row in card.splitlines() if re.match(r"\| -?\d+ \|", row)]
    assert {int(row[1]): int(row[3]) for row in rows} == base_topic_model.topic_sizes_


def _mixed_topic_corpus():
    """Small deterministic corpus where topic 0 mixes two clearly separated sub-themes."""
    groups = [
        (
            -1,
            ["random noise chatter", "misc unrelated chatter"],
            [[0.2, 0.2, 0.2, 0.8], [0.8, 0.2, 0.2, 0.2]],
        ),
        (
            0,
            [
                "space shuttle launch orbit",
                "nasa rocket planet mission",
                "moon satellite astronaut flight",
                "hockey puck ice skates",
                "goalie rink arena match",
                "team goals stadium hockey",
            ],
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.98, 0.05, 0.0, 0.0],
                [0.97, 0.0, 0.05, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.05, 0.98, 0.0, 0.0],
                [0.0, 0.97, 0.05, 0.0],
            ],
        ),
        (
            1,
            [
                "garden flowers soil rain",
                "trees forest leaves spring",
                "plants roots petals bloom",
                "shrubs grass lawn sunlight",
            ],
            [[0.0, 0.0, 1.0, 0.0]] * 4,
        ),
    ]
    docs, topics, embeddings = [], [], []
    for topic_id, topic_docs, vectors in groups:
        docs.extend(topic_docs)
        topics.extend([topic_id] * len(topic_docs))
        embeddings.extend(vectors)
    return docs, topics, np.array(embeddings, dtype=float)


def _four_topic_corpus():
    """Extend `_mixed_topic_corpus` with two smaller topics so edits can leave interior ID gaps."""
    docs, topics, embeddings = _mixed_topic_corpus()
    extra_groups = [
        (
            2,
            ["guitar piano melody chord", "violin drums concert song", "singer album chorus rhythm"],
            [[0.0, 0.0, 0.0, 1.0]] * 3,
        ),
        (
            3,
            ["pasta garlic olive recipe", "bread flour oven baking"],
            [[0.5, 0.5, 0.5, 0.0]] * 2,
        ),
    ]
    extra_vectors = []
    for topic_id, topic_docs, vectors in extra_groups:
        docs.extend(topic_docs)
        topics.extend([topic_id] * len(topic_docs))
        extra_vectors.extend(vectors)
    return docs, topics, np.vstack([embeddings, np.array(extra_vectors, dtype=float)])


def _recording_embedder(docs, embeddings):
    """Build a stub embedder that records the size of each batch it embeds."""
    from bertopic.backend import BaseEmbedder

    lookup = dict(zip(docs, embeddings))

    class RecordingEmbedder(BaseEmbedder):
        def __init__(self):
            self.batch_sizes = []

        def embed(self, documents, verbose=False):
            self.batch_sizes.append(len(documents))
            return np.array([lookup[doc] for doc in documents], dtype=float)

    return RecordingEmbedder()


def test_split_topics_separates_a_mixed_topic():
    """Splitting a mixed topic creates distinct sub-topics with real centroids and passes every rule."""
    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=topics)

    new_ids = model.split_topics(docs, topics_to_split=0, nr_topics=2, embeddings=embeddings)
    model._topics.check()

    assert len(new_ids) == 2
    assert len(model.topic_sizes_) == 4
    assert model.c_tf_idf_.shape[0] == 4
    assert set(model.topics_[2:5]) != set(model.topics_[5:8])
    assert len(set(model.topics_[2:5])) == 1
    assert len(set(model.topics_[5:8])) == 1
    assert set(model.topics_[2:8]) == set(new_ids)

    # Each split sub-topic gets the real centroid of its own rows and predicts matching queries
    space_id, hockey_id = model.topics_[2], model.topics_[5]
    assert np.allclose(model._topics[space_id].embedding, embeddings[2:5].mean(axis=0))
    assert np.allclose(model._topics[hockey_id].embedding, embeddings[5:8].mean(axis=0))
    predicted, _ = model.transform(
        ["orbit", "puck"], embeddings=np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    )
    assert list(predicted) == [space_id, hockey_id]

    # Splitting -1 turns outliers into normal topics and removes -1
    outlier_split = model.split_topics(docs, topics_to_split=-1, nr_topics=2, embeddings=embeddings)
    model._topics.check()
    assert len(outlier_split) == 2
    assert -1 not in model.topic_sizes_


def test_split_topics_without_embeddings_embeds_only_that_topic():
    """Without precomputed embeddings, `split_topics` embeds only the documents of the split topic."""
    docs, topics, embeddings = _mixed_topic_corpus()
    embedder = _recording_embedder(docs, embeddings)
    model = BERTopic(
        embedding_model=embedder, umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster()
    )
    model.fit(docs, embeddings=embeddings, y=topics)
    embedder.batch_sizes.clear()

    new_ids = model.split_topics(docs, topics_to_split=0, nr_topics=2)
    model._topics.check()

    assert embedder.batch_sizes == [6]
    assert set(model.topics_[2:8]) == set(new_ids)
    assert len(set(model.topics_[2:5])) == 1
    assert len(set(model.topics_[5:8])) == 1
    assert model.topics_[2] != model.topics_[5]


def test_split_topics_validates_inputs(tmp_path):
    """Invalid split requests and placeholder embedders raise ValueError without mutating the model."""
    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=topics)
    before = list(model.topics_)
    history_before = model.history_

    with pytest.raises(ValueError, match="does not exist"):
        model.split_topics(docs, topics_to_split=99, embeddings=embeddings)
    with pytest.raises(ValueError, match="nr_topics"):
        model.split_topics(docs, topics_to_split=0, nr_topics=1, embeddings=embeddings)
    with pytest.raises(ValueError, match="nr_topics"):
        model.split_topics(docs, topics_to_split=0, nr_topics=True, embeddings=embeddings)
    with pytest.raises(ValueError, match="cannot be split"):
        model.split_topics(docs, topics_to_split=-1, nr_topics=3, embeddings=embeddings)
    with pytest.raises(ValueError, match="match"):
        model.split_topics(docs[:-1], topics_to_split=0, embeddings=embeddings[:-1])
    with pytest.raises(ValueError, match="embedding"):
        model.split_topics(docs, topics_to_split=0)

    assert model.topics_ == before
    assert model.history_ == history_before

    # A safetensors model loaded without an embedding model holds a bare BaseEmbedder placeholder
    save_dir = tmp_path / "model_dir"
    model.save(str(save_dir), serialization="safetensors", save_ctfidf=True, save_embedding_model=False)
    loaded = BERTopic.load(str(save_dir))
    with pytest.raises(ValueError, match="embedding"):
        loaded.split_topics(docs, 0, nr_topics=2)
    assert loaded.topics_ == before
    assert loaded.history_ == history_before


def test_split_topics_batch_splits_in_one_pass(monkeypatch):
    """Passing a dict to `split_topics` splits every topic in one c-TF-IDF pass and records JSON history."""
    import json

    docs, topics, embeddings = _four_topic_corpus()
    embeddings = embeddings.copy()
    embeddings[10:12] = [0.0, 0.0, -1.0, 0.0]
    embedder = _recording_embedder(docs, embeddings)
    model = BERTopic(
        embedding_model=embedder, umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster()
    )
    model.fit(docs, embeddings=embeddings, y=topics)
    model.set_topic_labels({2: "Music", 3: "Cooking"})
    embedder.batch_sizes.clear()

    # Invalid batch inputs fail before embedding or mutating the model
    before_topics = list(model.topics_)
    before_history = len(model.history_)
    invalid_requests = [
        ({}, "empty"),
        ({0: 2, 99: 2}, "does not exist"),
        ({True: 2}, "does not exist"),
        ({"0": 2}, "does not exist"),
        ([0, 1], "does not exist"),
        (True, "does not exist"),
        ({0: 2, 1: 1}, "nr_topics"),
        ({0: 2, 1: True}, "nr_topics"),
        ({0: 2, 3: 5}, "cannot be split"),
    ]
    for request_arg, pattern in invalid_requests:
        with pytest.raises(ValueError, match=pattern):
            model.split_topics(docs, request_arg)
    assert embedder.batch_sizes == []
    assert model.topics_ == before_topics
    assert len(model.history_) == before_history

    # Batch split without renumbering runs one global c-TF-IDF pass and keeps untouched IDs
    original_ctfidf = model._c_tf_idf
    ctfidf_calls = []

    def counting_ctfidf(*args, **kwargs):
        ctfidf_calls.append(1)
        return original_ctfidf(*args, **kwargs)

    monkeypatch.setattr(model, "_c_tf_idf", counting_ctfidf)
    created = model.split_topics(
        docs, {np.int64(0): np.int64(2), 1: 2}, embeddings=embeddings, renumber=False
    )
    model._topics.check()
    assert len(ctfidf_calls) == 1
    assert created == {0: [4, 5], 1: [6, 7]}
    assert all(type(key) is int for key in created)
    assert model._topics.topic_ids() == [-1, 2, 3, 4, 5, 6, 7]
    assert model._topics[2].custom_label == "Music"
    assert model._topics[3].custom_label == "Cooking"
    assert set(model.topics_[2:8]) == {4, 5}
    assert len(set(model.topics_[2:5])) == 1 and len(set(model.topics_[5:8])) == 1
    assert set(model.topics_[8:12]) == {6, 7}
    assert len(set(model.topics_[8:10])) == 1 and len(set(model.topics_[10:12])) == 1
    assert json.loads(json.dumps(model.history_)) == model.history_
    assert model.history_[-1]["params"] == {
        "topics_to_split": {"0": 2, "1": 2},
        "renumber": False,
        "new_topics": {"0": [4, 5], "1": [6, 7]},
    }

    # Without precomputed embeddings, only the union of target rows is embedded in one call
    fresh = BERTopic(
        embedding_model=embedder, umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster()
    ).fit(docs, embeddings=embeddings, y=topics)
    embedder.batch_sizes.clear()
    music_embedding = fresh._topics[2].embedding.copy()
    renumbered = fresh.split_topics(docs, {0: 2, 1: 2})
    fresh._topics.check()
    assert embedder.batch_sizes == [10]
    assert fresh._topics.topic_ids() == [-1, 0, 1, 2, 3, 4, 5]
    assert set(renumbered) == {0, 1}
    assert set(fresh.topics_[2:8]) == set(renumbered[0])
    assert set(fresh.topics_[8:12]) == set(renumbered[1])
    assert set(renumbered[0]).isdisjoint(renumbered[1])
    assert np.allclose(fresh._topics[fresh.topics_[12]].embedding, music_embedding)
    assert fresh.history_[-1]["params"] == {
        "topics_to_split": {"0": 2, "1": 2},
        "renumber": True,
        "new_topics": {"0": renumbered[0], "1": renumbered[1]},
    }


@pytest.mark.parametrize("clusterer_name", ["kmeans", "hdbscan"])
def test_split_topics_keeps_in_memory_transform_working(clusterer_name):
    """`transform` predicts new sub-topics in memory after `split_topics` replaces the clusterer."""
    rng = np.random.default_rng(0)
    space = np.array([1.0, 0.3, 0.0]) + rng.normal(scale=0.01, size=(6, 3))
    hockey = np.array([1.0, -0.3, 0.0]) + rng.normal(scale=0.01, size=(6, 3))
    garden = np.array([-1.0, 0.0, 1.0]) + rng.normal(scale=0.01, size=(10, 3))
    embeddings = np.vstack([space, hockey, garden])
    docs = (
        [f"space rocket orbit launch {index}" for index in range(6)]
        + [f"hockey puck rink skates {index}" for index in range(6)]
        + [f"garden flower soil leaves {index}" for index in range(10)]
    )
    if clusterer_name == "kmeans":
        clusterer = KMeans(n_clusters=2, n_init=10, random_state=42)
    else:
        hdbscan = pytest.importorskip("hdbscan")
        embeddings = np.vstack([embeddings, [[0.0, 0.0, -5.0]]])
        docs.append("unrelated stray noise text")
        clusterer = hdbscan.HDBSCAN(min_cluster_size=8, min_samples=2, prediction_data=True)

    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=clusterer)
    model.fit(docs, embeddings=embeddings)

    # Confirm both sub-themes started in one non-outlier cluster distinct from the third group
    parent_id = model.topics_[0]
    assert parent_id != -1
    assert set(model.topics_[:12]) == {parent_id}
    assert set(model.topics_[12:22]) != {parent_id}
    if clusterer_name == "kmeans":
        assert -1 not in model.topics

    new_ids = model.split_topics(docs, parent_id, nr_topics=2, embeddings=embeddings)
    model.topics.check()

    space_id, hockey_id, garden_id = model.topics_[0], model.topics_[6], model.topics_[12]
    assert {space_id, hockey_id} == set(new_ids)
    assert space_id != hockey_id

    queries = np.array([[1.0, 0.3, 0.0], [1.0, -0.3, 0.0], [-1.0, 0.0, 1.0]])
    predicted, _ = model.transform(["orbit", "puck", "soil"], embeddings=queries)
    assert list(predicted) == [space_id, hockey_id, garden_id]
    assert type(model.hdbscan_model) is BaseCluster
    if clusterer_name == "kmeans":
        assert -1 not in predicted


def test_edits_without_renumbering_keep_other_topic_ids():
    """Passing `renumber=False` keeps untouched topic IDs and custom labels across chained edits."""
    for method in (BERTopic.merge_topics, BERTopic.split_topics, BERTopic.delete_topics):
        parameter = inspect.signature(method, follow_wrapped=False).parameters["renumber"]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is True

    docs, topics, embeddings = _four_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=topics)
    model.set_topic_labels({0: "Mixed", 1: "Garden", 2: "Music", 3: "Cooking"})

    # Deleting an interior topic leaves a gap instead of shifting topic 3 down
    model.delete_topics([2], renumber=False)
    model._topics.check()
    assert model._topics.topic_ids() == [-1, 0, 1, 3]
    assert model._topics[3].custom_label == "Cooking"
    assert model.history_[-1]["params"] == {"topics_to_delete": [2], "renumber": False}

    # Splitting topic 0 assigns fresh IDs above the current maximum and leaves 1 and 3 in place
    new_ids = model.split_topics(docs, topics_to_split=0, nr_topics=2, embeddings=embeddings, renumber=False)
    model._topics.check()
    assert new_ids == [4, 5]
    assert model._topics.topic_ids() == [-1, 1, 3, 4, 5]
    assert model._topics[1].custom_label == "Garden"
    assert model._topics[3].custom_label == "Cooking"
    assert model.history_[-1]["params"] == {
        "topics_to_split": 0,
        "nr_topics": 2,
        "renumber": False,
        "new_topics": [4, 5],
    }

    # Merging 4 into 3 makes topic 3 larger than topic 1 (5 vs 4 docs), yet IDs do not shift
    model.merge_topics(docs, [3, 4], renumber=False)
    model._topics.check()
    assert model._topics.topic_ids() == [-1, 1, 3, 5]
    assert model.topic_sizes_[3] == 5
    assert model.topic_sizes_[1] == 4
    assert model._topics[1].custom_label == "Garden"
    assert model.history_[-1]["params"] == {"topics_to_merge": [3, 4], "renumber": False}

    # Splitting -1 without renumbering removes -1 and keeps existing topic IDs unchanged
    outlier_ids = model.split_topics(
        docs, topics_to_split=-1, nr_topics=2, embeddings=embeddings, renumber=False
    )
    model._topics.check()
    assert outlier_ids == [6, 7]
    assert model._topics.topic_ids() == [1, 3, 5, 6, 7]
    assert model._topics[1].custom_label == "Garden"


def test_sort_topics_compacts_ids_and_moves_labels():
    """`sort_topics` orders topics by size, keeps labels and probabilities aligned, and clears hierarchy."""
    from bertopic._topics import TopicType

    with pytest.raises(ValueError):
        BERTopic().sort_topics()

    docs, topics, embeddings = _four_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=topics)

    # Leave an interior gap at 1 and invert sizes so topic 2 (7 docs) outgrows topic 0 (2 docs)
    model.delete_topics([1, 3], renumber=False)
    moved = list(model.topics_)
    for row_index in [index for index, topic_id in enumerate(moved) if topic_id == 0][:4]:
        moved[row_index] = 2
    model.update_topics(docs, topics=moved, embeddings=embeddings)
    assert model._topics.topic_ids() == [-1, 0, 2]
    assert model.topic_sizes_ == {-1: 8, 0: 2, 2: 7}

    model._topics.probabilities = np.tile(np.array([0.1, 0.2, 0.7]), (len(docs), 1))
    model.set_topic_labels({-1: "Noise", 0: "Small", 2: "Large"})
    model.hierarchical_topics(docs)
    assert model._hierarchy is not None

    mapping = model.sort_topics()
    model._topics.check()
    assert mapping == {-1: -1, 0: 1, 2: 0}
    assert model._topics.topic_ids() == [-1, 0, 1]
    assert model.topic_sizes_ == {-1: 8, 0: 7, 1: 2}
    assert model._topics[-1].custom_label == "Noise"
    assert model._topics[0].custom_label == "Large"
    assert model._topics[1].custom_label == "Small"
    assert np.allclose(model.probabilities_[0], [0.1, 0.7, 0.2])
    assert model._topics.get_mappings() == {-1: -1, 0: 1, 1: -1, 2: 0, 3: -1}
    assert model._hierarchy is None
    assert model.history_[-1] == {
        "action": "sort_topics",
        "params": {"renumbered": 2},
        "nr_topics": 2,
        "nr_outliers": 8,
    }

    # Zero-shot topics stay ahead of larger normal topics, and a second sort is a no-op
    model._topics[1].topic_type = TopicType.ZERO_SHOT
    model._topics[1].zeroshot_label = "Seed"
    assert model.sort_topics() == {-1: -1, 0: 1, 1: 0}
    assert model.history_[-1]["params"] == {"renumbered": 2}
    assert model.sort_topics() == {-1: -1, 0: 0, 1: 1}
    assert model.history_[-1]["params"] == {"renumbered": 0}
    model._topics.check()


def test_history_tracks_every_operation():
    """Every fit and edit appends a JSON-safe history entry, and refitting resets it."""
    import json

    from sklearn.cluster import MiniBatchKMeans
    from sklearn.feature_extraction.text import CountVectorizer

    from bertopic.vectorizers import OnlineCountVectorizer

    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=topics)

    assert model.history_ == [
        {
            "action": "fit",
            "params": {"nr_documents": len(docs), "nr_topics": None},
            "nr_topics": 2,
            "nr_outliers": 2,
        }
    ]

    # Mutating the returned history list must not alter the model's stored log
    copied = model.history_
    copied[0]["params"]["nr_documents"] = 0
    copied.append({"action": "tampered"})
    assert len(model.history_) == 1
    assert model.history_[0]["params"]["nr_documents"] == len(docs)

    model.set_topic_labels({0: "Mixed", 1: "Garden"})
    new_ids = model.split_topics(docs, topics_to_split=0, nr_topics=2, embeddings=embeddings)
    model.update_topics(docs, n_gram_range=(1, 2), top_n_words=5)
    assert "vectorizer_model" not in model.history_[-1]["params"]
    model.update_topics(docs, vectorizer_model=CountVectorizer())
    assert model.history_[-1]["params"]["vectorizer_model"] == "CountVectorizer"
    model.merge_topics(docs, new_ids)
    model.delete_topics([1], renumber=False)
    model.sort_topics()
    model.reduce_topics(docs, nr_topics=2)

    # Reassigning rows records the moved count rather than the full assignment list
    moved = list(model.topics_)
    moved[0] = 0
    model.update_topics(docs, topics=np.array(moved))
    assert model.history_[-1]["params"]["moved_documents"] == 1
    assert "topics" not in model.history_[-1]["params"]

    assert [entry["action"] for entry in model.history_] == [
        "fit",
        "set_topic_labels",
        "split_topics",
        "update_topics",
        "update_topics",
        "merge_topics",
        "delete_topics",
        "sort_topics",
        "reduce_topics",
        "update_topics",
    ]
    assert json.loads(json.dumps(model.history_)) == model.history_
    assert model.history_[2]["params"]["new_topics"] == new_ids
    assert model.history_[2]["nr_topics"] == 3
    assert model.history_[6]["nr_topics"] == 1
    assert model.history_[6]["nr_outliers"] > 2

    # merge_models and partial_fit record their own steps, and refitting resets history
    merged = BERTopic.merge_models([model, copy.deepcopy(model)], min_similarity=0.8)
    assert merged.history_ == [
        {
            "action": "merge_models",
            "params": {"nr_models": 2, "min_similarity": 0.8},
            "nr_topics": 1,
            "nr_outliers": merged.topic_sizes_.get(-1, 0),
        }
    ]

    online = BERTopic(
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=MiniBatchKMeans(n_clusters=2, random_state=0),
        vectorizer_model=OnlineCountVectorizer(),
    )
    online.partial_fit(docs[:6], embeddings[:6])
    online.partial_fit(docs[6:], embeddings[6:])
    assert [(entry["action"], entry["params"]) for entry in online.history_] == [
        ("partial_fit", {"nr_documents": 6}),
        ("partial_fit", {"nr_documents": len(docs) - 6}),
    ]

    model.fit(docs, embeddings=embeddings, y=topics)
    assert [entry["action"] for entry in model.history_] == ["fit"]


@pytest.mark.parametrize("serialization", ["pickle", "safetensors"])
def test_history_persists_across_saves(serialization, tmp_path):
    """Saved models preserve `history_` and keep recording subsequent edits after loading."""
    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=topics)
    model.set_topic_labels({0: "Mixed"})
    model.delete_topics([1])

    target = tmp_path / f"model_{serialization}"
    save_kwargs = {"save_embedding_model": False}
    if serialization == "safetensors":
        save_kwargs["save_ctfidf"] = True
    model.save(target, serialization=serialization, **save_kwargs)

    loaded = BERTopic.load(target)
    assert loaded.history_ == model.history_
    loaded.set_topic_labels({0: "Renamed"})
    assert len(loaded.history_) == len(model.history_) + 1
    assert loaded.history_[-1]["action"] == "set_topic_labels"


def test_edit_methods_reject_invalid_inputs():
    """Invalid topic IDs, empty edits, and mixed merge groups raise ValueError without mutating state."""
    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster()).fit(
        docs, embeddings=embeddings, y=topics
    )
    model.split_topics(docs, 0, nr_topics=2, embeddings=embeddings, renumber=False)
    model.hierarchical_topics(docs)
    hierarchy_before = model._hierarchy
    history_before = model.history_
    assert hierarchy_before is not None

    for bad_merge in (
        1,
        [],
        [1],
        [1, 1],
        [[1, 2], [2, 3]],
        [1, 99],
        "12",
        b"\x01\x02",
        [1, [2, 3]],
        [[1, 2], 3],
        [True, 2],
        [[True, 2]],
    ):
        with pytest.raises(ValueError):
            model.merge_topics(docs, bad_merge)
    for bad_delete in (-1, [-1], [99], True, [True], [], [[1]], "1", b"\x01", 1.5):
        with pytest.raises(ValueError):
            model.delete_topics(bad_delete)
    for bad_labels in ({1: "Valid", 99: "Missing"}, {True: "One"}, {1.0: "One"}):
        with pytest.raises(ValueError):
            model.set_topic_labels(bad_labels)

    assert model.custom_labels_ is None
    assert model._hierarchy is hierarchy_before
    assert model.history_ == history_before
    assert model.topics.topic_ids() == [-1, 1, 2, 3]

    # NumPy integers and generators are accepted and normalized to plain ints
    model.set_topic_labels({np.int64(1): "Garden"})
    assert model.topics[1].custom_label == "Garden"
    model.merge_topics(docs, (topic_id for topic_id in (np.int64(2), np.int64(3))), renumber=False)
    model.delete_topics([np.int64(1)], renumber=False)
    model.topics.check()
    assert model.topics.topic_ids() == [-1, 2]


def test_edit_methods_accept_positional_arguments():
    """Positional calls to `update_topics`, `merge_topics`, and `delete_topics` continue to bind."""
    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster()).fit(
        docs, embeddings=embeddings, y=topics
    )
    model.split_topics(docs, 0, nr_topics=2, embeddings=embeddings)

    model.update_topics(docs, None, list(model.topics_), 5)
    assert model.top_n_words == 5
    model.merge_topics(docs, [0, 1])
    model.topics.check()
    assert len(model.topics.topic_ids(outliers=False)) == 2
    model.delete_topics([1])
    model.topics.check()
    assert len(model.topics.topic_ids(outliers=False)) == 1


def test_edit_methods_work_with_polars_output():
    """Topic edits, sorting, and history return polars DataFrames when configured."""
    import bertopic

    polars = pytest.importorskip("polars")
    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster()).fit(
        docs, embeddings=embeddings, y=topics
    )

    bertopic.set_output("polars")
    try:
        model.split_topics(docs, 0, nr_topics=2, embeddings=embeddings, renumber=False)
        info = model.get_topic_info()
        assert isinstance(info, polars.DataFrame)
        assert isinstance(model.get_topic_freq(), polars.DataFrame)
        assert isinstance(model.get_document_info(docs), polars.DataFrame)
        assert info["Topic"].to_list() == [-1, 1, 2, 3]

        model.set_topic_labels({2: "Subtopic"})
        mapping = model.sort_topics()
        sorted_info = model.get_topic_info()
        assert isinstance(sorted_info, polars.DataFrame)
        assert "CustomName" in sorted_info.columns
        assert sorted_info["Topic"].to_list() == [-1, 0, 1, 2]
        assert set(mapping.values()) == {-1, 0, 1, 2}
        assert [entry["action"] for entry in model.history_] == [
            "fit",
            "split_topics",
            "set_topic_labels",
            "sort_topics",
        ]
    finally:
        bertopic.set_output("pandas")
