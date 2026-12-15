"""Sequences of operations on fitted models, with the topics checked after every step.

The invariants in `tests/test_invariants.py` hold for freshly fitted models. Several bugs
appeared only after more than one step, such as fitting twice, merging and then reducing,
or reducing outliers and then reducing topics. Each test here runs one such sequence on a
copy of a fitted model and calls `Topics.check()` after every step.
"""

import copy
import tempfile

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from bertopic import BERTopic


def fit_again(topic_model, documents, embeddings):
    return topic_model.fit(documents, embeddings)


def learn_another_batch(topic_model, documents, embeddings):
    topic_model.partial_fit(documents[:100], embeddings[:100])

    # The batch leaves out at least one topic
    assert set(topic_model.topic_sizes_) - set(topic_model.topics_[-100:])
    return topic_model


def merge_two_topics(topic_model, documents, embeddings):
    topic_model.merge_topics(documents, [0, 1])
    return topic_model


def reduce_to_ten_topics(topic_model, documents, embeddings):
    topic_model.reduce_topics(documents, nr_topics=10)
    return topic_model


def delete_a_topic(topic_model, documents, embeddings):
    topic_model.delete_topics([1])
    return topic_model


def set_labels(topic_model, documents, embeddings):
    topic_model.set_topic_labels({0: "first", 1: "second"})
    return topic_model


def reduce_outliers(topic_model, documents, embeddings):
    topics = topic_model.reduce_outliers(
        documents, topic_model.topics_, strategy="embeddings", embeddings=embeddings
    )

    # Each outlier moves to its nearest topic, found by topic ID, or stays one when no topic is similar
    outliers = [index for index, topic in enumerate(topic_model.topics_) if topic == -1]
    topic_ids = topic_model._topics.topic_ids(outliers=False)
    topic_embeddings = [topic_model._topics[topic_id].embedding for topic_id in topic_ids]
    similarity = cosine_similarity(embeddings[outliers], topic_embeddings)
    nearest = [topic_ids[row.argmax()] if row.max() > 0 else -1 for row in similarity]
    assert [topics[index] for index in outliers] == nearest

    topic_model.update_topics(documents, topics=topics, embeddings=embeddings)
    return topic_model


def leave_a_gap(topic_model, documents, embeddings):
    # Topic 1's documents move to topic 0, so the topic IDs skip 1
    topics = [0 if topic == 1 else topic for topic in topic_model.topics_]
    topic_model.update_topics(documents, topics=topics, embeddings=embeddings)
    return topic_model


def save_and_load(topic_model, documents, embeddings):
    with tempfile.TemporaryDirectory() as directory:
        topic_model.save(directory, serialization="safetensors", save_ctfidf=True, save_embedding_model=False)
        topic_model = BERTopic.load(directory)

    # Without its cluster model, a loaded model predicts by similarity, so each topic's embedding finds its topic
    topic_ids = topic_model._topics.topic_ids()
    topic_embeddings = np.array([topic_model._topics[topic_id].embedding for topic_id in topic_ids])
    predictions, _ = topic_model.transform([""] * len(topic_ids), topic_embeddings)
    assert list(predictions) == topic_ids
    return topic_model


def build_a_hierarchy(topic_model, documents, embeddings):
    hierarchy = topic_model.hierarchical_topics(documents)

    # Every topic is a leaf of the tree under its own ID and name, and the root holds them all
    topic_ids = topic_model._topics.topic_ids(outliers=False)
    leaves = {}
    for row in hierarchy.to_dict("records"):
        for side in ["Left", "Right"]:
            if int(row[f"Child_{side}_ID"]) in topic_ids:
                leaves[int(row[f"Child_{side}_ID"])] = row[f"Child_{side}_Name"]
    assert leaves == {topic_id: topic_model._topics[topic_id].label for topic_id in topic_ids}
    assert sorted(hierarchy["Topics"][0]) == topic_ids
    return topic_model


def merge_with_a_copy(topic_model, documents, embeddings):
    return BERTopic.merge_models([topic_model, copy.deepcopy(topic_model)])


def split_a_topic(topic_model, documents, embeddings):
    largest = max(
        (topic_id for topic_id in topic_model.topic_sizes_ if topic_id != -1),
        key=topic_model.topic_sizes_.get,
    )
    new_ids = topic_model.split_topics(documents, topics_to_split=largest, nr_topics=2, embeddings=embeddings)
    assert len(new_ids) == 2
    return topic_model


def undo_last_step(topic_model, documents, embeddings):
    topic_model.undo()
    return topic_model


def delete_without_renumbering(topic_model, documents, embeddings):
    topic_model.delete_topics([1], renumber=False)
    assert 1 not in topic_model.topic_sizes_
    assert {0, 2, 3, 4} <= set(topic_model.topic_sizes_)
    return topic_model


def merge_without_renumbering(topic_model, documents, embeddings):
    topic_model.merge_topics(documents, [2, 3], renumber=False)
    assert 3 not in topic_model.topic_sizes_
    assert {0, 2, 4} <= set(topic_model.topic_sizes_)
    return topic_model


def split_without_renumbering(topic_model, documents, embeddings):
    new_ids = topic_model.split_topics(
        documents, topics_to_split=0, nr_topics=2, embeddings=embeddings, renumber=False
    )
    assert len(new_ids) == 2
    assert 0 not in topic_model.topic_sizes_
    assert {2, 4, *new_ids} <= set(topic_model.topic_sizes_)
    return topic_model


def label_then_sort_topics(topic_model, documents, embeddings):
    labels = {topic_id: f"label-{topic_id}" for topic_id in topic_model._topics.topic_ids()}
    topic_model.set_topic_labels(labels)
    mapping = topic_model.sort_topics()
    non_outliers = topic_model._topics.topic_ids(outliers=False)
    assert non_outliers == list(range(len(non_outliers)))
    for old_id, new_id in mapping.items():
        assert topic_model._topics[new_id].custom_label == labels[old_id]
    return topic_model


@pytest.mark.parametrize(
    ("model", "steps"),
    [
        pytest.param("kmeans_pca_topic_model", [fit_again], id="fit twice"),
        pytest.param("base_topic_model", [merge_two_topics, reduce_to_ten_topics], id="merge, then reduce"),
        pytest.param(
            "kmeans_pca_topic_model",
            [merge_two_topics, reduce_to_ten_topics],
            id="merge, then reduce without outliers",
        ),
        pytest.param(
            "base_topic_model",
            [reduce_outliers, reduce_to_ten_topics],
            id="reduce outliers, then reduce topics",
        ),
        pytest.param(
            "base_topic_model", [delete_a_topic, merge_two_topics, delete_a_topic], id="delete, merge, delete"
        ),
        pytest.param(
            "kmeans_pca_topic_model",
            [delete_a_topic, merge_two_topics, delete_a_topic],
            id="delete, merge, delete without outliers",
        ),
        pytest.param("base_topic_model", [set_labels, reduce_to_ten_topics], id="set labels, then reduce"),
        pytest.param(
            "base_topic_model",
            [leave_a_gap, reduce_outliers],
            id="gap, then reduce outliers",
        ),
        pytest.param(
            "base_topic_model",
            [leave_a_gap, save_and_load],
            id="gap, then save and load",
        ),
        pytest.param("base_topic_model", [leave_a_gap, build_a_hierarchy], id="gap, then build a hierarchy"),
        pytest.param(
            "kmeans_pca_topic_model",
            [save_and_load, merge_two_topics, reduce_to_ten_topics],
            id="save and load, then merge and reduce",
        ),
        pytest.param(
            "base_topic_model",
            [merge_with_a_copy, delete_a_topic],
            id="merge models, then delete",
        ),
        pytest.param(
            "online_topic_model", [learn_another_batch, delete_a_topic], id="learn another batch, then delete"
        ),
        pytest.param(
            "zeroshot_topic_model",
            [reduce_to_ten_topics, delete_a_topic],
            id="zero-shot, reduce, then delete",
        ),
        pytest.param(
            "base_topic_model",
            [split_a_topic, merge_two_topics],
            id="split, then merge",
        ),
        pytest.param(
            "kmeans_pca_topic_model",
            [delete_a_topic, split_a_topic],
            id="delete, then split without outliers",
        ),
        pytest.param(
            "base_topic_model",
            [merge_two_topics, split_a_topic, undo_last_step, undo_last_step],
            id="merge, split, then undo twice",
        ),
        pytest.param(
            "base_topic_model",
            [
                delete_without_renumbering,
                merge_without_renumbering,
                split_without_renumbering,
                label_then_sort_topics,
                undo_last_step,
            ],
            id="edit without renumbering, label, sort, then undo",
        ),
    ],
)
def test_a_sequence_of_operations_keeps_every_rule(model, steps, documents, document_embeddings, request):
    """After every step the topics keep their rules, and new documents go to topics that exist."""
    topic_model = copy.deepcopy(request.getfixturevalue(model))

    for step in steps:
        topic_model = step(topic_model, documents, document_embeddings)
        topic_model._topics.check()

        # A cluster model still finds outliers once every fitted outlier has a topic
        predictions, _ = topic_model.transform(documents, document_embeddings)
        assert set(predictions) <= {*topic_model.topic_sizes_, -1}
