import copy
import pytest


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
def test_class(model, documents, classes, request):
    topic_model = copy.deepcopy(request.getfixturevalue(model))
    topics_per_class_global = topic_model.topics_per_class(documents, classes=classes, global_tuning=True)
    topics_per_class_local = topic_model.topics_per_class(documents, classes=classes, global_tuning=False)

    assert topics_per_class_global["Frequency"].sum() == len(documents)
    assert topics_per_class_local["Frequency"].sum() == len(documents)
    assert set(topics_per_class_global["Topic"].unique()) == set(topic_model.topics_)
    assert set(topics_per_class_local["Topic"].unique()) == set(topic_model.topics_)
    assert len(topics_per_class_global["Class"].unique()) == len(set(classes))
    assert len(topics_per_class_local["Class"].unique()) == len(set(classes))


def test_topics_per_class_does_not_depend_on_how_topics_are_numbered(gap_topic_models, documents, classes):
    """With topic 1 left out, each topic gets the words per class it gets when the IDs have no gap."""
    gap, no_gap = gap_topic_models

    with_gap = gap.topics_per_class(documents, classes=classes)
    without_gap = no_gap.topics_per_class(documents, classes=classes)

    assert list(with_gap["Topic"]) == [topic + 1 if topic > 0 else topic for topic in without_gap["Topic"]]
    assert list(with_gap["Words"]) == list(without_gap["Words"])
