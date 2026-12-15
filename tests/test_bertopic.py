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


def test_split_topic_separates_a_mixed_topic():
    """Splitting a mixed topic creates distinct sub-topics with real centroids and passes every rule."""
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=topics)

    new_ids = model.split_topic(docs, topic=0, nr_topics=2, embeddings=embeddings)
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
    outlier_split = model.split_topic(docs, topic=-1, nr_topics=2, embeddings=embeddings)
    model._topics.check()
    assert len(outlier_split) == 2
    assert -1 not in model.topic_sizes_


def test_split_topic_without_embeddings_embeds_only_that_topic():
    """Without precomputed embeddings, `split_topic` embeds only the documents of the split topic."""
    from bertopic.backend import BaseEmbedder
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    docs, topics, embeddings = _mixed_topic_corpus()
    lookup = dict(zip(docs, embeddings))

    class RecordingEmbedder(BaseEmbedder):
        def __init__(self):
            self.batch_sizes = []

        def embed(self, documents, verbose=False):
            self.batch_sizes.append(len(documents))
            return np.array([lookup[doc] for doc in documents], dtype=float)

    embedder = RecordingEmbedder()
    model = BERTopic(
        embedding_model=embedder, umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster()
    )
    model.fit(docs, embeddings=embeddings, y=topics)
    embedder.batch_sizes.clear()

    new_ids = model.split_topic(docs, topic=0, nr_topics=2)
    model._topics.check()

    assert embedder.batch_sizes == [6]
    assert set(model.topics_[2:8]) == set(new_ids)
    assert len(set(model.topics_[2:5])) == 1
    assert len(set(model.topics_[5:8])) == 1
    assert model.topics_[2] != model.topics_[5]


def test_split_topic_validates_inputs():
    """Invalid split requests raise clear ValueErrors without mutating the model."""
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=topics)
    before = list(model.topics_)

    with pytest.raises(ValueError, match="does not exist"):
        model.split_topic(docs, topic=99, embeddings=embeddings)
    with pytest.raises(ValueError, match="nr_topics"):
        model.split_topic(docs, topic=0, nr_topics=1, embeddings=embeddings)
    with pytest.raises(ValueError, match="nr_topics"):
        model.split_topic(docs, topic=0, nr_topics=True, embeddings=embeddings)
    with pytest.raises(ValueError, match="cannot be split"):
        model.split_topic(docs, topic=-1, nr_topics=3, embeddings=embeddings)
    with pytest.raises(ValueError, match="match"):
        model.split_topic(docs[:-1], topic=0, embeddings=embeddings[:-1])
    with pytest.raises(ValueError, match="embedding"):
        model.split_topic(docs, topic=0)

    assert model.topics_ == before


def test_history_and_undo_track_every_edit_and_restore_state():
    """Every edit appends a JSON-safe trajectory entry, and undos restore topics and vectorizer state."""
    import json

    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=topics)

    assert len(model.history_) == 1
    assert model.history_[0] == {
        "action": "fit",
        "params": {"nr_documents": len(docs), "nr_topics": None},
        "nr_topics": 2,
        "nr_outliers": 2,
    }
    with pytest.raises(ValueError, match="Nothing to undo"):
        model.undo()

    # Mutating the returned history list must not alter the model's stored trajectory
    snapshot_copy = model.history_
    snapshot_copy.append({"action": "tampered"})
    assert len(model.history_) == 1

    # Chain every edit type and record key state before each step
    model.set_topic_labels({0: "Mixed", 1: "Garden"})
    new_ids = model.split_topic(docs, topic=0, nr_topics=2, embeddings=embeddings)
    before_ngram_width = model.c_tf_idf_.shape[1]
    model.update_topics(docs, n_gram_range=(1, 2), top_n_words=5)
    assert model.c_tf_idf_.shape[1] > before_ngram_width
    assert model.top_n_words == 5
    idf_before_merge = model.ctfidf_model._idf_diag.toarray().copy()
    model.merge_topics(docs, new_ids)
    model.delete_topics([1])
    model.reduce_topics(docs, nr_topics=2)

    actions = [entry["action"] for entry in model.history_]
    assert actions == [
        "fit",
        "set_topic_labels",
        "split_topic",
        "update_topics",
        "merge_topics",
        "delete_topics",
        "reduce_topics",
    ]
    assert json.loads(json.dumps(model.history_)) == model.history_
    assert model.history_[2]["params"]["new_topics"] == new_ids
    assert model.history_[2]["nr_topics"] == 3
    assert model.history_[5]["nr_topics"] == 1
    assert model.history_[5]["nr_outliers"] > 2

    # Undo every edit in reverse order and check restored invariants at each step
    assert model.undo()["params"]["reverted"] == "reduce_topics"
    assert model.undo()["params"]["reverted"] == "delete_topics"
    assert len(model.topic_sizes_) == 3
    assert model.undo()["params"]["reverted"] == "merge_topics"
    assert len(model.topic_sizes_) == 4
    assert np.array_equal(model.ctfidf_model._idf_diag.toarray(), idf_before_merge)
    assert model.undo()["params"]["reverted"] == "update_topics"
    assert model.top_n_words == 10
    assert model.c_tf_idf_.shape[1] == before_ngram_width
    # Restored vectorizer_model and ctfidf_model stay compatible with restored c_tf_idf_
    distr, _ = model.approximate_distribution(docs)
    assert distr.shape == (len(docs), 3)

    assert model.undo()["params"]["reverted"] == "split_topic"
    assert model.custom_labels_ is not None
    assert "Mixed" in model.custom_labels_
    assert model.undo()["params"]["reverted"] == "set_topic_labels"
    assert model.custom_labels_ is None
    assert model.topics_ == topics
    model._topics.check()

    with pytest.raises(ValueError, match="Nothing to undo"):
        model.undo()
    assert [entry["action"] for entry in model.history_[-6:]] == ["undo"] * 6

    # Reassigning rows records only the moved count, and refitting resets history and snapshots
    moved = list(model.topics_)
    moved[0] = 1
    model.update_topics(docs, topics=np.array(moved))
    assert model.history_[-1]["params"] == {"moved_documents": 1}
    model.fit(docs, embeddings=embeddings, y=topics)
    assert [entry["action"] for entry in model.history_] == ["fit"]
    with pytest.raises(ValueError, match="Nothing to undo"):
        model.undo()


def test_undo_skips_heavy_models_and_rolls_back_failed_edits():
    """Snapshotting never deepcopies heavy models or vectorizers, and failed edits roll back cleanly."""
    from sklearn.feature_extraction.text import CountVectorizer

    from bertopic.backend import BaseEmbedder
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction
    from bertopic.representation import BaseRepresentation

    class NoDeepcopyEmbedder(BaseEmbedder):
        def __deepcopy__(self, memo):
            raise AssertionError("embedding_model must not be deepcopied")

    class NoDeepcopyUMAP(BaseDimensionalityReduction):
        def __deepcopy__(self, memo):
            raise AssertionError("umap_model must not be deepcopied")

    class NoDeepcopyCluster(BaseCluster):
        def __deepcopy__(self, memo):
            raise AssertionError("hdbscan_model must not be deepcopied")

    class NoDeepcopyVectorizer(CountVectorizer):
        def __deepcopy__(self, memo):
            raise AssertionError("vectorizer_model must not be deepcopied")

    class FailingRepresentation(BaseRepresentation):
        def extract_topics(self, topic_model, corpus, topic_representations, c_tf_idf):
            raise RuntimeError("boom")

    docs, topics, embeddings = _mixed_topic_corpus()
    model = BERTopic(
        embedding_model=NoDeepcopyEmbedder(),
        umap_model=NoDeepcopyUMAP(),
        hdbscan_model=NoDeepcopyCluster(),
        vectorizer_model=NoDeepcopyVectorizer(),
    )
    model.fit(docs, embeddings=embeddings, y=topics)
    probs = np.full((len(docs), 3), 1 / 3)
    model._topics.probabilities = probs

    model.set_topic_labels({0: "Mixed"})
    assert model._snapshots[-1][1]["_topics"].probabilities is probs
    model.undo()
    assert model.probabilities_ is probs

    model.merge_topics(docs, [0, 1])
    assert model.probabilities_.shape == (len(docs), 2)
    model.undo()
    assert model.topics_ == topics
    assert model.probabilities_ is probs

    # A failing edit must roll back state and leave history and undo stack untouched
    history_before = model.history_
    rep_before = model.representation_model
    with pytest.raises(RuntimeError, match="boom"):
        model.update_topics(docs, top_n_words=5, representation_model=FailingRepresentation())

    assert model.topics_ == topics
    assert model.top_n_words == 10
    assert model.representation_model is rep_before
    assert model.history_ == history_before
    with pytest.raises(ValueError, match="Nothing to undo"):
        model.undo()


@pytest.mark.parametrize("serialization", ["pickle", "safetensors"])
def test_history_persists_across_saves_without_undo_snapshots(serialization, tmp_path):
    """Saved models preserve `history_` while leaving in-memory undo snapshots out of disk files."""
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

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

    # Saving must leave the live model's undo stack intact
    expected_history = model.history_
    model.undo()
    assert len(model.topic_sizes_) == 3

    loaded = BERTopic.load(target)
    assert loaded.history_ == expected_history
    with pytest.raises(ValueError, match="Nothing to undo"):
        loaded.undo()

    # A loaded model can still record and undo subsequent edits
    loaded.set_topic_labels({0: "Renamed"})
    assert loaded.undo()["params"]["reverted"] == "set_topic_labels"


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


def test_edits_without_renumbering_keep_other_topic_ids():
    """Passing `renumber=False` keeps untouched topic IDs and custom labels across chained edits."""
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    for method in (BERTopic.merge_topics, BERTopic.split_topic, BERTopic.delete_topics):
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
    new_ids = model.split_topic(docs, topic=0, nr_topics=2, embeddings=embeddings, renumber=False)
    model._topics.check()
    assert new_ids == [4, 5]
    assert model._topics.topic_ids() == [-1, 1, 3, 4, 5]
    assert model._topics[1].custom_label == "Garden"
    assert model._topics[3].custom_label == "Cooking"
    assert model.history_[-1]["params"] == {
        "topic": 0,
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
    outlier_ids = model.split_topic(docs, topic=-1, nr_topics=2, embeddings=embeddings, renumber=False)
    model._topics.check()
    assert outlier_ids == [6, 7]
    assert model._topics.topic_ids() == [1, 3, 5, 6, 7]
    assert model._topics[1].custom_label == "Garden"


def test_sort_topics_compacts_ids_moves_labels_and_supports_undo():
    """`sort_topics` orders topics by size, keeps labels and probabilities aligned, and can be undone."""
    from bertopic._topics import TopicType
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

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

    probs = np.tile(np.array([0.1, 0.2, 0.7]), (len(docs), 1))
    model._topics.probabilities = probs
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

    # Undoing restores the gapped IDs, labels, probability column order, and hierarchy
    assert model.undo()["params"] == {"reverted": "sort_topics"}
    model._topics.check()
    assert model._topics.topic_ids() == [-1, 0, 2]
    assert model._topics[0].custom_label == "Small"
    assert model._topics[2].custom_label == "Large"
    assert np.allclose(model.probabilities_[0], [0.1, 0.2, 0.7])
    assert model._hierarchy is not None

    # Zero-shot topics stay ahead of larger normal topics, and a second sort is a no-op
    model._topics[0].topic_type = TopicType.ZERO_SHOT
    model._topics[0].zeroshot_label = "Seed"
    assert model.sort_topics() == {-1: -1, 0: 0, 2: 1}
    assert model.history_[-1]["params"] == {"renumbered": 1}
    assert model.sort_topics() == {-1: -1, 0: 0, 1: 1}
    assert model.history_[-1]["params"] == {"renumbered": 0}
    model._topics.check()
