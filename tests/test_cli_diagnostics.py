import inspect

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from bertopic._topics import Keywords, Topic, Topics, TopicType
from bertopic.backend import BaseEmbedder
from bertopic.cli._diagnostics import (
    check_topics,
    count_inversions,
    diagnose_topics,
    format_topic_label,
    mean_centroid_similarity,
)


class _DictEmbedder(BaseEmbedder):
    def __init__(self, vectors: dict[str, list[float]]):
        super().__init__()
        self._vectors = vectors

    def embed(self, documents, verbose: bool = False) -> np.ndarray:
        return np.asarray([self._vectors[text] for text in documents], dtype=np.float32)


def _make_topics() -> tuple[Topics, np.ndarray]:
    """Build a Topics object with an outlier, a zero-shot topic, a gap in IDs, and a size inversion."""
    items = {
        -1: Topic(id=-1, representations={"Main": Keywords([("noise", 1.0)])}, nr_documents=1),
        0: Topic(
            id=0,
            representations={"Main": Keywords([("seed", 1.0)])},
            embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
            topic_type=TopicType.ZERO_SHOT,
            nr_documents=1,
            custom_label="Seed",
        ),
        2: Topic(
            id=2,
            representations={"Main": Keywords([("space", 1.0), ("", 0.0), ("orbit", 0.5)])},
            embedding=np.array([0.0, 1.0, 0.0], dtype=np.float32),
            nr_documents=2,
        ),
        5: Topic(
            id=5,
            representations={"Main": Keywords([("garden", 1.0), ("soil", 0.5)])},
            embedding=np.array([0.0, 0.0, 1.0], dtype=np.float32),
            nr_documents=3,
        ),
    }
    predictions = [-1, 0, 2, 2, 5, 5, 5]
    embeddings = np.array(
        [
            [0.0, 0.0, 0.0],  # -1
            [1.0, 0.0, 0.0],  # 0 (singleton, zero-shot)
            [0.0, 1.0, 0.0],  # 2 (tight)
            [0.0, 1.0, 0.0],  # 2
            [0.0, 0.0, 1.0],  # 5 (spread out, includes a zero vector)
            [0.0, 0.0, 0.0],  # 5
            [0.0, 1.0, 1.0],  # 5
        ],
        dtype=np.float32,
    )
    return Topics(topics=items, predictions=predictions), embeddings


def test_diagnose_topics_and_mean_centroid_similarity():
    topics, embeddings = _make_topics()
    # Only normal topics (2 has size 2, 5 has size 3) count; zero-shot topic 0 (size 1) is ignored
    assert count_inversions(topics) == 1
    assert format_topic_label(topics[0]) == "Seed"
    assert format_topic_label(topics[2]) == "space, orbit"
    assert format_topic_label(Topic(id=9)) == ""

    similarities = mean_centroid_similarity(topics, embeddings)
    assert set(similarities) == {0, 2, 5}
    assert similarities[2] == 1.0
    assert 0.0 < similarities[5] < similarities[2]

    assert inspect.signature(diagnose_topics).parameters["top"].default == 8
    report = diagnose_topics(topics, embeddings, top=2)
    assert report["overview"] == {
        "nr_documents": 7,
        "nr_topics": 3,
        "nr_outliers": 1,
        "outlier_pct": 14.29,
        "size_min": 1,
        "size_median": 2.0,
        "size_max": 3,
        "unlabeled": 2,
        "size_inversions": 1,
    }
    assert "largest" not in report and "smallest" not in report
    assert len(report["most_similar_pairs"]) == 2
    # Centered orthogonal 3-topic vectors have pairwise cosine -0.5
    assert report["pair_similarity_median"] == -0.5
    assert report["mean_similarities"] == similarities
    assert report["mean_similarity_median"] == 1.0
    # Singleton topic 0 is excluded from spread-out split candidates
    assert [item["id"] for item in report["lowest_similarity"]] == [5, 2]
    assert report["lowest_similarity"][1]["topic"] == "space, orbit"

    # top=0 returns only the overview without computing pairwise similarities
    overview_only = diagnose_topics(topics, top=0)
    assert overview_only["most_similar_pairs"] == [] and overview_only["lowest_similarity"] == []
    assert overview_only["mean_similarities"] == {}
    assert overview_only["pair_similarity_median"] is None and overview_only["mean_similarity_median"] is None

    # Without embeddings, mean similarity is omitted and pairs keep descending order (including negatives)
    topics[0].embedding = np.array([0.0, -1.0, 0.5], dtype=np.float32)
    without_embeddings = diagnose_topics(topics)
    pairs = [(pair["first_topic"], pair["second_topic"]) for pair in without_embeddings["most_similar_pairs"]]
    assert pairs == [(0, 5), (2, 5), (0, 2)]
    assert without_embeddings["most_similar_pairs"][-1]["similarity"] < 0
    assert without_embeddings["pair_similarity_median"] == -0.4472
    assert without_embeddings["lowest_similarity"] == []
    assert without_embeddings["mean_similarities"] == {}
    assert without_embeddings["mean_similarity_median"] is None

    # Shape mismatches fail loudly, including on an all-outlier model
    with pytest.raises(ValueError, match="expected 7"):
        mean_centroid_similarity(topics, embeddings[:3])
    with pytest.raises(ValueError, match="width"):
        mean_centroid_similarity(topics, np.zeros((7, 2), dtype=np.float32))

    outliers_only = Topics(topics={-1: Topic(id=-1, nr_documents=2)}, predictions=[-1, -1])
    empty_report = diagnose_topics(outliers_only, np.zeros((2, 3), dtype=np.float32))
    assert empty_report["overview"]["nr_topics"] == 0
    assert empty_report["most_similar_pairs"] == [] and empty_report["lowest_similarity"] == []
    assert empty_report["mean_similarities"] == {}
    assert empty_report["pair_similarity_median"] is None and empty_report["mean_similarity_median"] is None
    with pytest.raises(ValueError, match="expected 2"):
        diagnose_topics(outliers_only, np.zeros((1, 3), dtype=np.float32))


def test_check_topics_labels_and_swaps(monkeypatch):
    topics, _ = _make_topics()
    topics[2].custom_label = "Garden"
    topics[5].custom_label = "Space"

    # check_topics must not call Topics.check()
    monkeypatch.setattr(topics, "check", lambda: (_ for _ in ()).throw(AssertionError("called check")))

    plain = check_topics(topics)
    assert plain["missing_labels"] == []
    assert plain["duplicate_labels"] == {}
    assert plain["size_inversions"] == 1
    assert plain["flagged_labels"] == []
    assert plain["centered"] is False

    embedder = _DictEmbedder({"Seed": [1.0, 0.0, 0.0], "Space": [0.0, 1.0, 0.0], "Garden": [0.0, 0.0, 1.0]})
    checked = check_topics(topics, embedding_model=embedder, margin=0.1)
    assert checked["centered"] is True
    assert {item["topic"]: item["best_topic"] for item in checked["flagged_labels"]} == {2: 5, 5: 2}
    assert all(item["best_similarity"] > item["own_similarity"] for item in checked["flagged_labels"])
    # Centered orthogonal 3-topic vectors have cosine 1.0 vs -0.5 (gap 1.5)
    assert check_topics(topics, embedding_model=embedder, margin=2.1)["flagged_labels"] == []

    with pytest.raises(ValueError, match="embedding"):
        check_topics(topics, embedding_model=BaseEmbedder())
    wrong_width = _DictEmbedder({"Seed": [1.0, 0.0], "Space": [0.0, 1.0], "Garden": [1.0, 1.0]})
    with pytest.raises(ValueError, match="width"):
        check_topics(topics, embedding_model=wrong_width)

    topics[5].custom_label = "Garden"
    topics[0].custom_label = None
    duplicates = check_topics(topics)
    assert duplicates["missing_labels"] == [0]
    assert duplicates["duplicate_labels"] == {"Garden": [2, 5]}


def test_zeroshot_labels_are_respected_without_mixing_fields():
    topics, _ = _make_topics()
    topics[0].custom_label = None
    topics[0].zeroshot_label = "Seed"
    topics[2].custom_label = "Space"
    topics[5].custom_label = "Garden"

    assert format_topic_label(topics[0]) == "Seed"
    assert diagnose_topics(topics, top=0)["overview"]["unlabeled"] == 0
    assert check_topics(topics)["missing_labels"] == []
    assert topics[0].custom_label is None

    # Duplicate detection catches a custom label colliding with a zero-shot label
    topics[2].custom_label = "Seed"
    assert check_topics(topics)["duplicate_labels"] == {"Seed": [0, 2]}

    # A custom label takes precedence while leaving zeroshot_label intact
    topics[0].custom_label = "Custom Seed"
    assert format_topic_label(topics[0]) == "Custom Seed"
    assert topics[0].zeroshot_label == "Seed"


def test_check_topics_centers_narrow_cone_and_handles_small_label_sets():
    # Narrow-cone topic vectors and offset label vectors (raw swap gap is well below 0.1)
    topics, _ = _make_topics()
    topics[0].embedding = np.array([10.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    topics[2].embedding = np.array([10.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    topics[5].embedding = np.array([10.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    topics[2].custom_label = "Garden"
    topics[5].custom_label = "Space"
    cone_vectors = {
        "Seed": [10.0, 1.0, 0.0, 0.0, 2.0],
        "Space": [10.0, 0.0, 1.0, 0.0, 2.0],
        "Garden": [10.0, 0.0, 0.0, 1.0, 2.0],
    }
    raw_gap = float(
        cosine_similarity([cone_vectors["Garden"]], [topics[5].embedding])[0, 0]
        - cosine_similarity([cone_vectors["Garden"]], [topics[2].embedding])[0, 0]
    )
    assert 0.0 < raw_gap < 0.02

    cone_report = check_topics(topics, embedding_model=_DictEmbedder(cone_vectors), margin=0.1)
    assert cone_report["centered"] is True
    assert {item["topic"]: item["best_topic"] for item in cone_report["flagged_labels"]} == {2: 5, 5: 2}

    # A single labeled topic skips centering so its vector is not collapsed to zero
    single_topics, _ = _make_topics()
    single_topics[0].custom_label = None
    single_topics[2].custom_label = "Garden"
    ortho = _DictEmbedder({"Garden": [0.0, 0.0, 1.0]})
    single_report = check_topics(single_topics, embedding_model=ortho, margin=0.1)
    assert single_report["centered"] is False
    assert {item["topic"]: item["best_topic"] for item in single_report["flagged_labels"]} == {2: 5}

    # Two identical labels collapse to zero after centering without raising or emitting NaN
    single_topics[5].custom_label = "Garden"
    dup_report = check_topics(single_topics, embedding_model=ortho, margin=0.1)
    assert dup_report["centered"] is True
    assert dup_report["duplicate_labels"] == {"Garden": [2, 5]}
    assert dup_report["flagged_labels"] == []


def test_diagnose_topics_centers_narrow_cone_and_small_counts():
    # Four narrow-cone topics whose exact float32 centroid mean is [10, 0, 0, 0]
    centroids = {
        0: [10.0, 1.0, 0.25, 0.0],
        1: [10.0, 1.0, -0.25, 0.0],
        2: [10.0, -1.0, 1.0, 0.0],
        3: [10.0, -1.0, -1.0, 0.0],
    }
    items = {
        topic_id: Topic(
            id=topic_id,
            representations={"Main": Keywords([(f"word{topic_id}", 1.0)])},
            embedding=np.array(vector, dtype=np.float32),
            nr_documents=2,
        )
        for topic_id, vector in centroids.items()
    }
    predictions = [0, 0, 1, 1, 2, 2, 3, 3]
    embeddings = np.array(
        [
            centroids[0],
            centroids[0],
            centroids[1],
            centroids[1],
            [10.0, -1.0, 1.0, 2.0],  # spread out in topic 2 (raw cosine > 0.98)
            [10.0, -1.0, 1.0, -2.0],
            centroids[3],
            centroids[3],
        ],
        dtype=np.float32,
    )
    snapshot = embeddings.copy()
    report = diagnose_topics(Topics(topics=items, predictions=predictions), embeddings)
    np.testing.assert_array_equal(embeddings, snapshot)
    top_pair = report["most_similar_pairs"][0]
    assert (top_pair["first_topic"], top_pair["second_topic"]) == (0, 1)
    assert top_pair["similarity"] == pytest.approx(15.0 / 17.0, abs=1e-4)
    assert report["pair_similarity_median"] < -0.5
    assert report["mean_similarities"][0] == 1.0
    assert report["mean_similarities"][2] == pytest.approx(1.0 / np.sqrt(3.0), abs=1e-4)
    assert report["lowest_similarity"][0]["id"] == 2

    # Two topics keep pairwise cosine uncentered (not forced to -1) while centering member spread
    two_items = {
        0: Topic(id=0, embedding=np.array([10.0, 1.0, 0.0], dtype=np.float32), nr_documents=2),
        1: Topic(id=1, embedding=np.array([10.0, -1.0, 0.0], dtype=np.float32), nr_documents=2),
    }
    two_embeddings = np.array(
        [[10.0, 1.0, 0.0], [10.0, 1.0, 0.0], [10.0, -1.0, 2.0], [10.0, -1.0, -2.0]],
        dtype=np.float32,
    )
    two_report = diagnose_topics(Topics(topics=two_items, predictions=[0, 0, 1, 1]), two_embeddings)
    assert two_report["most_similar_pairs"][0]["similarity"] == pytest.approx(99.0 / 101.0, abs=1e-4)
    assert two_report["mean_similarities"][0] == 1.0
    assert two_report["mean_similarities"][1] == pytest.approx(1.0 / np.sqrt(5.0), abs=1e-4)

    # One topic stays uncentered so its centroid does not collapse to zero
    one_items = {0: Topic(id=0, embedding=np.array([10.0, 0.0], dtype=np.float32), nr_documents=2)}
    one_embeddings = np.array([[10.0, 1.0], [10.0, -1.0]], dtype=np.float32)
    one_report = diagnose_topics(Topics(topics=one_items, predictions=[0, 0]), one_embeddings)
    assert one_report["most_similar_pairs"] == []
    assert one_report["mean_similarities"][0] > 0.99

    # Identical centroids collapse to zero and return finite 0.0 similarities without NaN
    same_items = {
        topic_id: Topic(id=topic_id, embedding=np.array([10.0, 0.0], dtype=np.float32), nr_documents=1)
        for topic_id in range(3)
    }
    same_embeddings = np.array([[10.0, 1.0], [10.0, -1.0], [10.0, 0.5]], dtype=np.float32)
    same_report = diagnose_topics(Topics(topics=same_items, predictions=[0, 1, 2]), same_embeddings)
    assert all(pair["similarity"] == 0.0 for pair in same_report["most_similar_pairs"])
    assert same_report["mean_similarities"] == {0: 0.0, 1: 0.0, 2: 0.0}
