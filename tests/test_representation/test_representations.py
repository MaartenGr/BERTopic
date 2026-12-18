import copy
import pytest
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer

from bertopic import BERTopic
from bertopic._corpus import Corpus
from bertopic.cluster import BaseCluster
from bertopic.dimensionality import BaseDimensionalityReduction
from bertopic.representation import MaximalMarginalRelevance
from bertopic.representation._mmr import mmr


@pytest.mark.parametrize(
    "model",
    [
        ("kmeans_pca_topic_model"),
        ("base_topic_model"),
        ("custom_topic_model"),
        ("merged_topic_model"),
        ("reduced_topic_model"),
    ],
)
def test_update_topics(model, documents, request):
    topic_model = copy.deepcopy(request.getfixturevalue(model))
    old_ctfidf = topic_model.c_tf_idf_
    old_topics = topic_model.topics_

    topic_model.update_topics(documents, n_gram_range=(1, 3))

    assert old_ctfidf.shape[1] < topic_model.c_tf_idf_.shape[1]
    assert old_topics == topic_model.topics_

    updated_topics = [topic if topic != 1 else 0 for topic in old_topics]
    topic_model.update_topics(documents, topics=updated_topics, n_gram_range=(1, 3))

    assert len(set(old_topics)) - 1 == len(set(topic_model.topics_))

    old_topics = topic_model.topics_
    updated_topics = [topic if topic != 2 else 0 for topic in old_topics]
    topic_model.update_topics(documents, topics=updated_topics, n_gram_range=(1, 3))

    assert len(set(old_topics)) - 1 == len(set(topic_model.topics_))


def test_update_topics_moves_topic_embeddings(kmeans_pca_topic_model, documents):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    embeddings, sizes = topic_model.topic_embeddings_, topic_model.topic_sizes_

    # Merge topic 1 into topic 0
    topics = [0 if topic == 1 else topic for topic in topic_model.topics_]
    topic_model.update_topics(documents, topics=topics)

    # Topic 0's embedding is the size-weighted mean of both, as merge_topics gives
    expected = np.average(embeddings[:2], axis=0, weights=[sizes[0], sizes[1]])
    assert topic_model.topic_embeddings_.shape == (len(embeddings) - 1, embeddings.shape[1])
    assert np.allclose(topic_model.topic_embeddings_[0], expected)


def test_update_topics_with_embeddings(kmeans_pca_topic_model, documents, document_embeddings):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    topics = [0 if topic == 1 else topic for topic in topic_model.topics_]
    topic_model.update_topics(documents, topics=topics, embeddings=document_embeddings)

    # With the documents' own embeddings, topic 0's embedding is their centroid
    expected = document_embeddings[np.array(topics) == 0].mean(axis=0)
    assert np.allclose(topic_model.topic_embeddings_[0], expected)


def test_update_topics_moves_documents_between_topics(kmeans_pca_topic_model, documents):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)

    # Move five documents from topic 0 to topic 1, keeping the same set of topics
    moved = [index for index, topic in enumerate(topic_model.topics_) if topic == 0][:5]
    topics = [1 if index in moved else topic for index, topic in enumerate(topic_model.topics_)]
    topic_model.update_topics(documents, topics=topics)

    assert topic_model.topics_ == topics
    assert topic_model.topic_sizes_ == {topic: topics.count(topic) for topic in set(topics)}


def test_update_topics_with_more_documents(base_topic_model, documents):
    # As when the rest of a corpus was predicted with transform after fitting on a sample
    topic_model = copy.deepcopy(base_topic_model)
    topics = topic_model.topics_ + topic_model.topics_[:20]
    topic_model.update_topics(documents + documents[:20], topics=topics)

    assert topic_model.topics_ == topics
    assert len(topic_model.get_document_info(documents + documents[:20])) == len(topics)


def test_update_topics_keeps_the_models_own(representation_topic_model, documents):
    topic_model = copy.deepcopy(representation_topic_model)
    before = (topic_model.vectorizer_model, topic_model.ctfidf_model, topic_model.representation_model)
    topic_model.update_topics(documents)
    after = (topic_model.vectorizer_model, topic_model.ctfidf_model, topic_model.representation_model)

    assert after == before


@pytest.mark.parametrize(
    "model",
    [
        ("kmeans_pca_topic_model"),
        ("base_topic_model"),
        ("custom_topic_model"),
        ("merged_topic_model"),
        ("reduced_topic_model"),
        ("online_topic_model"),
    ],
)
def test_extract_representations(model, documents, document_embeddings, request):
    topic_model = copy.deepcopy(request.getfixturevalue(model))
    corpus = Corpus(documents=documents, topics=np.array(topic_model.topics_), embeddings=document_embeddings)

    topic_model._extract_representations(corpus)

    assert topic_model.c_tf_idf_.shape[0] == len(set(topic_model.topics_))
    assert topic_model.c_tf_idf_.shape[1] > 100

    freq = topic_model.get_topic_freq()
    assert isinstance(freq, pd.DataFrame)
    assert len(freq["Topic"].unique()) == len(set(topic_model.topics_))
    assert len(freq["Topic"].unique()) == len(freq)


@pytest.mark.parametrize(
    "model",
    [
        ("kmeans_pca_topic_model"),
        ("base_topic_model"),
        ("custom_topic_model"),
        ("merged_topic_model"),
        ("reduced_topic_model"),
        ("online_topic_model"),
    ],
)
def test_extract_representations_custom_cv(model, documents, document_embeddings, request):
    topic_model = copy.deepcopy(request.getfixturevalue(model))
    corpus = Corpus(documents=documents, topics=np.array(topic_model.topics_), embeddings=document_embeddings)

    cv = CountVectorizer(ngram_range=(1, 2))
    topic_model.vectorizer_model = cv
    topic_model._extract_representations(corpus)

    assert topic_model.c_tf_idf_.shape[0] == len(set(topic_model.topics_))
    assert topic_model.c_tf_idf_.shape[1] > 100

    freq = topic_model.get_topic_freq()
    assert isinstance(freq, pd.DataFrame)
    assert len(freq["Topic"].unique()) == len(set(topic_model.topics_))
    assert len(freq["Topic"].unique()) == len(freq)


@pytest.mark.parametrize(
    "model",
    [
        ("kmeans_pca_topic_model"),
        ("base_topic_model"),
        ("custom_topic_model"),
        ("merged_topic_model"),
        ("reduced_topic_model"),
        ("online_topic_model"),
    ],
)
@pytest.mark.parametrize("reduced_topics", [2, 4, 10])
def test_topic_reduction(model, reduced_topics, documents, request):
    topic_model = copy.deepcopy(request.getfixturevalue(model))
    old_topics = copy.deepcopy(topic_model.topics_)
    old_freq = topic_model.get_topic_freq()

    topic_model.reduce_topics(documents, nr_topics=reduced_topics)

    new_freq = topic_model.get_topic_freq()

    if model != "online_topic_model":
        assert old_freq["Count"].sum() == new_freq["Count"].sum()
    assert len(old_freq["Topic"].unique()) == len(old_freq)
    assert len(new_freq["Topic"].unique()) == len(new_freq)
    assert len(topic_model.topics_) == len(old_topics)
    assert topic_model.topics_ != old_topics


@pytest.mark.parametrize(
    "model",
    [
        ("kmeans_pca_topic_model"),
        ("base_topic_model"),
        ("custom_topic_model"),
        ("merged_topic_model"),
        ("reduced_topic_model"),
        ("online_topic_model"),
    ],
)
def test_topic_reduction_edge_cases(model, documents, document_embeddings, request):
    topic_model = copy.deepcopy(request.getfixturevalue(model))
    nr_topics_before = len(set(topic_model.topics_))

    # Set nr_topics higher than existing topics — reduction should be a no-op
    topic_model.nr_topics = nr_topics_before + 100
    corpus = Corpus(documents=documents, topics=np.array(topic_model.topics_), embeddings=document_embeddings)

    corpus = topic_model._reduce_topics(corpus)

    nr_topics_after = len(set(topic_model.topics_))
    assert nr_topics_before == nr_topics_after


def test_auto_reduction_with_every_document_an_outlier(documents, document_embeddings):
    # BaseCluster takes the topics as given, here every document an outlier
    topic_model = BERTopic(
        umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster(), nr_topics="auto"
    )
    topic_model.fit(documents, document_embeddings, y=[-1] * len(documents))
    assert set(topic_model.topics_) == {-1}


def test_nr_topics_counts_the_outlier_topic(documents, document_embeddings):
    # BaseCluster takes the topics as given, here an outlier topic and five others
    topic_model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster(), nr_topics=4)
    topic_model.fit(documents, document_embeddings, y=[index % 6 - 1 for index in range(len(documents))])
    assert len(topic_model.topic_sizes_) == 4
    assert -1 in topic_model.topic_sizes_


@pytest.mark.parametrize(
    "model",
    [
        ("kmeans_pca_topic_model"),
        ("base_topic_model"),
        ("custom_topic_model"),
        ("merged_topic_model"),
        ("reduced_topic_model"),
        ("online_topic_model"),
    ],
)
def test_find_topics(model, request):
    topic_model = copy.deepcopy(request.getfixturevalue(model))
    similar_topics, similarity = topic_model.find_topics("car")

    assert np.mean(similarity) > 0.1
    assert len(similar_topics) > 0


def test_find_topics_with_a_list(base_topic_model):
    # One term in a list finds what the term finds, and several terms are averaged into one query
    assert base_topic_model.find_topics(["car"]) == base_topic_model.find_topics("car")
    topics, _ = base_topic_model.find_topics(["car", "engine"])
    assert len(topics) == 5


def test_find_topics_leaves_out_the_outlier_topic(base_topic_model):
    # The outlier topic holds what fits no topic, so it is not a topic to find
    topics = set(base_topic_model.topic_sizes_)
    assert -1 in topics

    found, _ = base_topic_model.find_topics("car", top_n=len(topics))
    assert set(found) == topics - {-1}


def test_mmr_with_fewer_words_than_top_n():
    words = ["space", "nasa", "orbit"]
    selected = mmr(np.ones((1, 3)), np.eye(3), words, top_n=10)
    assert sorted(selected) == sorted(words)


def test_mmr_without_an_embedding_model_keeps_top_n_words(kmeans_pca_topic_model, documents):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    topic_model.embedding_model = None
    with pytest.warns(UserWarning, match="embedding_model"):
        topic_model.update_topics(documents, representation_model=MaximalMarginalRelevance())
    assert {len(words) for words in topic_model.get_topics().values()} == {10}


def test_repeated_documents_are_representative_only_once(kmeans_pca_topic_model, documents):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    topics = topic_model.topics_

    # Repeat the first 300 documents three times, as cross-posts or boilerplate would be
    topic_model.update_topics(documents + documents[:300] * 3, topics=topics + topics[:300] * 3)
    for representative_docs in topic_model.representative_docs_.values():
        assert len(representative_docs) == len(set(representative_docs))


def fast_model(embedding_model, representation_model):
    """A model with fast sub-models, since clustering is not what these tests check."""
    return BERTopic(
        embedding_model=embedding_model,
        umap_model=PCA(n_components=5, random_state=42),
        hdbscan_model=KMeans(n_clusters=5, random_state=42),
        representation_model=representation_model,
    )


def test_aspects_start_from_the_ctfidf_keywords(
    documents, document_embeddings, embedding_model, uppercase_label
):
    representation_model = {"Main": uppercase_label, "MMR": MaximalMarginalRelevance()}
    topic_model = fast_model(embedding_model, representation_model).fit(documents, document_embeddings)

    # Main runs once on the c-TF-IDF keywords, and the MMR aspect picks from them, not from Main's labels
    assert len(uppercase_label.calls) == 1
    assert {len(keywords.words) for keywords in uppercase_label.calls[0].values()} == {30}
    assert {len(words) for words in topic_model.topic_aspects_["MMR"].values()} == {10}


def test_generate_topic_labels_from_a_label_aspect(
    documents, document_embeddings, embedding_model, uppercase_label
):
    topic_model = fast_model(embedding_model, {"Label": uppercase_label}).fit(documents, document_embeddings)
    labels = topic_model.generate_topic_labels(aspect="Label", topic_prefix=False)
    assert all(label.isupper() for label in labels)


# Each of these views runs the Main representation model on its own c-TF-IDF keywords only when asked to,
# since it then runs once per timestamp, class or merged topic
APPLY_THE_MAIN_MODEL = {
    "over time": lambda model, docs, groups, **kwargs: model.topics_over_time(docs, groups, **kwargs).Words,
    "per class": lambda model, docs, groups, **kwargs: model.topics_per_class(docs, groups, **kwargs).Words,
    "hierarchy": lambda model, docs, groups, **kwargs: model.hierarchical_topics(docs, **kwargs).Parent_Name,
}


@pytest.mark.parametrize("variation", APPLY_THE_MAIN_MODEL.values(), ids=APPLY_THE_MAIN_MODEL.keys())
def test_variations_apply_the_main_model_when_asked(
    variation, kmeans_pca_topic_model, documents, uppercase_label
):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    topic_model.representation_model = uppercase_label
    groups = [index % 3 for index in range(len(documents))]

    # By default the keywords come from c-TF-IDF alone, so the representation model never runs
    variation(topic_model, documents, groups)
    assert uppercase_label.calls == []

    # A topic whose documents in a group are all empty has no words to raise, so none may be left lowercase
    assert not variation(topic_model, documents, groups, use_representation_model=True).str.islower().any()


def test_edits_rerun_aspects_and_chained_models_only_on_changed_topics(
    documents, document_embeddings, embedding_model, uppercase_label
):
    """Dict aspects, chained models, and KeyBERT receive only changed topics with aligned c-TF-IDF rows."""
    from transformers.pipelines.base import Pipeline

    from bertopic._topics import Label
    from bertopic.representation import BaseRepresentation, KeyBERTInspired, ZeroShotClassification

    class AlignmentChecker(BaseRepresentation):
        def __init__(self):
            self.seen_topics = []

        def extract_topics(self, topic_model, corpus, topic_representations, c_tf_idf):
            assert corpus.topic_ids() == list(topic_representations)
            assert c_tf_idf.shape[0] == len(topic_representations)
            self.seen_topics.append(list(topic_representations))
            return {topic_id: Label(f"CHECK_{topic_id}") for topic_id in topic_representations}

    @Pipeline.register
    class FakeZeroShotPipeline:
        def __init__(self):
            self.call_sizes = []

        def __call__(self, descriptions, candidate_topics, **kwargs):
            self.call_sizes.append(len(descriptions))
            return [{"labels": [candidate_topics[0]], "scores": [0.95]} for _ in descriptions]

    # 1. Dict without Main: Main c-TF-IDF updates globally; named aspects rerun only on merged topic
    checker = AlignmentChecker()
    zs_pipeline = FakeZeroShotPipeline()

    model = fast_model(
        embedding_model,
        {
            "Label": uppercase_label,
            "Check": checker,
            "KeyBERT": KeyBERTInspired(),
            "MMR": MaximalMarginalRelevance(),
            "ZeroShot": ZeroShotClassification(["tech", "sports"], model=zs_pipeline),
        },
    ).fit(documents, document_embeddings)

    assert len(uppercase_label.calls[-1]) == 5
    assert zs_pipeline.call_sizes == [5]
    untouched_before = {
        topic_id: (
            model.topic_aspects_["Label"][topic_id],
            model.topic_aspects_["KeyBERT"][topic_id],
            model.topic_aspects_["MMR"][topic_id],
        )
        for topic_id in (0, 3, 4)
    }
    sizes_before = dict(model.topic_sizes_)

    model.merge_topics(documents, [1, 2])
    model._topics.check()

    assert len(uppercase_label.calls[-1]) == 1
    assert len(checker.seen_topics[-1]) == 1
    assert zs_pipeline.call_sizes == [5, 1]
    assert model.c_tf_idf_.shape[0] == 4

    # Find each untouched topic by its unchanged document count and confirm its aspects stayed intact
    merged_id = checker.seen_topics[-1][0]
    for old_id, old_aspects in untouched_before.items():
        matches = [
            topic_id
            for topic_id, size in model.topic_sizes_.items()
            if topic_id != merged_id and size == sizes_before[old_id]
        ]
        assert any(
            (
                model.topic_aspects_["Label"][topic_id],
                model.topic_aspects_["KeyBERT"][topic_id],
                model.topic_aspects_["MMR"][topic_id],
            )
            == old_aspects
            for topic_id in matches
        )

    # 2. Dict with Main + chained list: both Main and Chain run only on the single merged topic
    main_checker = AlignmentChecker()
    chain_model = fast_model(
        embedding_model,
        {"Main": main_checker, "Chain": [KeyBERTInspired(), MaximalMarginalRelevance()]},
    ).fit(documents, document_embeddings)
    chain_model.merge_topics(documents, [3, 4])
    chain_model._topics.check()

    assert len(main_checker.seen_topics[-1]) == 1
    assert all(len(words) == 10 for words in chain_model.topic_aspects_["Chain"].values())


def test_multimodal_merge_reruns_media_representation_only_for_merged_topic():
    """Merging multimodal topics preserves untouched topics' Media representations."""
    PIL = pytest.importorskip("PIL.Image")

    from bertopic.representation import MultiModalRepresentation

    images = [PIL.new("RGB", (16, 16), color) for color in ("red", "red", "blue", "blue", "green", "green")]
    captions = [
        "red apple fruit",
        "red cherry berry",
        "blue ocean water",
        "blue sky cloud",
        "green forest leaf",
        "green grass moss",
    ]
    embeddings = np.repeat(np.eye(3, 4), 2, axis=0)
    media_rep = MultiModalRepresentation(model=lambda items: ["caption"] * len(items))
    calls = []
    original_extract = media_rep.extract_topics

    def counting_extract(topic_model, corpus, topic_representations, c_tf_idf, embeddings=None):
        calls.append(list(topic_representations))
        return original_extract(topic_model, corpus, topic_representations, c_tf_idf, embeddings=embeddings)

    media_rep.extract_topics = counting_extract
    model = BERTopic(
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=BaseCluster(),
        representation_model={"Media": media_rep},
    )
    model.fit(captions, embeddings=embeddings, images=images, y=[0, 0, 1, 1, 2, 2])
    assert calls == [[0, 1, 2]]
    untouched_media = model._topics[2].representations["Media"]

    model.merge_topics(captions, [0, 1], images=images)
    model._topics.check()

    assert len(calls) == 2
    assert len(calls[-1]) == 1
    assert model._topics[1].representations["Media"] is untouched_media


@pytest.mark.parametrize("serialization", ["pickle", "safetensors"])
def test_keybert_inspired_requires_embedding_model(tmp_path, serialization):
    """`KeyBERTInspired` raises a clear ValueError when a model has no `embedding_model` attached."""
    from bertopic.representation import KeyBERTInspired

    docs = ["space rocket orbit", "moon planet launch", "garden flower soil", "forest tree leaf"]
    embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=[0, 0, 1, 1])

    path = tmp_path / ("model.pkl" if serialization == "pickle" else "model_dir")
    save_kwargs = {"serialization": serialization, "save_embedding_model": False}
    if serialization == "safetensors":
        save_kwargs["save_ctfidf"] = True
    model.save(str(path), **save_kwargs)
    loaded = BERTopic.load(str(path))

    with pytest.raises(ValueError, match=r"BERTopic\.load"):
        loaded.update_topics(docs, representation_model=KeyBERTInspired())

    assert loaded.representation_model is None
    assert len(loaded.history_) == 1


def test_mmr_with_placeholder_embedder_keeps_top_n_words(tmp_path):
    """`MaximalMarginalRelevance` warns and keeps `top_n_words` on a placeholder `BaseEmbedder`."""
    from bertopic.backend import BaseEmbedder

    docs = [
        "space rocket orbit shuttle launch",
        "moon planet star galaxy comet",
        "garden flower soil petal bloom",
        "forest tree leaf root branch",
    ]
    embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    model.fit(docs, embeddings=embeddings, y=[0, 0, 1, 1])

    save_dir = tmp_path / "model_dir"
    model.save(str(save_dir), serialization="safetensors", save_ctfidf=True, save_embedding_model=False)
    loaded = BERTopic.load(str(save_dir))
    assert type(loaded.embedding_model) is BaseEmbedder

    with pytest.warns(UserWarning, match="embedding_model"):
        loaded.update_topics(docs, representation_model=MaximalMarginalRelevance(top_n_words=3))
    assert {len(words) for words in loaded.get_topics().values()} == {3}
