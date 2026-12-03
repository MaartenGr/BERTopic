import copy
import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from bertopic import BERTopic


@pytest.mark.parametrize(
    "model",
    [
        ("kmeans_pca_topic_model"),
        ("custom_topic_model"),
        ("merged_topic_model"),
        ("reduced_topic_model"),
        ("online_topic_model"),
    ],
)
def test_dynamic(model, documents, request):
    topic_model = copy.deepcopy(request.getfixturevalue(model))
    timestamps = [i % 10 for i in range(len(documents))]
    topics_over_time = topic_model.topics_over_time(documents, timestamps)

    assert topics_over_time.Frequency.sum() == len(documents)
    assert set(topics_over_time.Topic.unique()) == set(topic_model.topics_)
    assert len(topics_over_time.Timestamp.unique()) == len(set(timestamps))


def test_evolution_tuning_updates_c_tf_idf():
    docs = [
        "alpha alpha alpha",
        "alpha alpha",
        "beta",
        "beta",
        "gamma gamma gamma",
        "gamma gamma",
        "delta",
        "delta",
    ]
    timestamps = [1, 1, 2, 2, 1, 1, 2, 2]
    embeddings = np.array(
        [
            [10.0, 0.0, 0.1],
            [10.1, 0.1, 0.0],
            [9.9, -0.1, 0.1],
            [10.2, 0.0, -0.1],
            [-10.0, 0.0, 0.1],
            [-10.1, 0.1, 0.0],
            [-9.9, -0.1, 0.1],
            [-10.2, 0.0, -0.1],
        ]
    )

    topic_model = BERTopic(
        umap_model=PCA(n_components=2, random_state=42),
        hdbscan_model=KMeans(n_clusters=2, random_state=42, n_init=10),
    )
    topic_model.fit(docs, embeddings=embeddings)

    tot_no_evolution = topic_model.topics_over_time(
        docs,
        timestamps,
        evolution_tuning=False,
        global_tuning=False,
    )
    tot_with_evolution = topic_model.topics_over_time(
        docs,
        timestamps,
        evolution_tuning=True,
        global_tuning=False,
    )

    t2_no_evo = tot_no_evolution.loc[tot_no_evolution.Timestamp == 2].set_index("Topic")["Words"].to_dict()
    t2_evo = tot_with_evolution.loc[tot_with_evolution.Timestamp == 2].set_index("Topic")["Words"].to_dict()

    assert t2_evo != t2_no_evo
    all_t2_evo_words = " ".join(t2_evo.values())
    assert "alpha" in all_t2_evo_words
    assert "gamma" in all_t2_evo_words
