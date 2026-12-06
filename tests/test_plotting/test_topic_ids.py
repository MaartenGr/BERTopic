"""The plots find a topic's data by its ID, so they draw the same with or without a gap in the topic IDs."""

import copy
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from bertopic.plotting import _datamap as datamap


def labelled(topic_model):
    """A copy of the model whose custom labels come from its keywords, so they do not depend on topic IDs."""
    topic_model = copy.deepcopy(topic_model)
    topic_model.set_topic_labels(
        {
            topic: "Label of " + "_".join(word for word, _ in topic_model.get_topic(topic)[:3])
            for topic in topic_model.topic_sizes_
        }
    )
    return topic_model


@pytest.fixture(scope="module")
def labelled_models(gap_topic_models):
    """Both gap models, labelled once, since every copy holds an embedding model that only a full collection frees."""
    return [labelled(topic_model) for topic_model in gap_topic_models]


def drawn_labels(figure):
    """Every custom label the figure shows, wherever it shows it."""
    return sorted(re.findall(r"Label of (\w+)", json.dumps(figure.to_plotly_json(), default=str)))


PLOTS = {
    "barchart": lambda model, topics, **_: model.visualize_barchart(topics=topics, custom_labels=True),
    "heatmap": lambda model, topics, **_: model.visualize_heatmap(topics=topics, custom_labels=True),
    "topics": lambda model, topics, **_: model.visualize_topics(topics=topics, custom_labels=True),
    "documents": lambda model, topics, documents, reduced_embeddings, **_: model.visualize_documents(
        documents, reduced_embeddings=reduced_embeddings, topics=topics, custom_labels=True
    ),
    "term rank": lambda model, **_: model.visualize_term_rank(custom_labels=True),
    "topics over time": lambda model, topics, documents, **_: model.visualize_topics_over_time(
        model.topics_over_time(documents, [index % 10 for index in range(len(documents))]),
        topics=topics,
        custom_labels=True,
    ),
    "topics per class": lambda model, topics, documents, classes, **_: model.visualize_topics_per_class(
        model.topics_per_class(documents, classes=classes), topics=topics, custom_labels=True
    ),
    "hierarchy": lambda model, documents, **_: model.visualize_hierarchy(
        hierarchical_topics=model.hierarchical_topics(documents), custom_labels=True
    ),
    "hierarchical documents": lambda model, topics, documents, reduced_embeddings, **_: (
        model.visualize_hierarchical_documents(
            documents,
            model.hierarchical_topics(documents),
            reduced_embeddings=reduced_embeddings,
            topics=topics,
            custom_labels=True,
        )
    ),
}


@pytest.mark.parametrize("plot", PLOTS.values(), ids=PLOTS.keys())
def test_numbering_does_not_change_a_plot(plot, labelled_models, documents, classes, reduced_embeddings):
    """With topic 1 left out, a plot shows each topic's custom label as it does when the IDs have no gap."""
    gap, no_gap = labelled_models
    inputs = dict(documents=documents, classes=classes, reduced_embeddings=reduced_embeddings)

    # Topics 2, 3 and 4 of the model with the gap are topics 1, 2 and 3 of the other
    with_gap = drawn_labels(plot(gap, topics=[2, 3, 4], **inputs))
    without_gap = drawn_labels(plot(no_gap, topics=[1, 2, 3], **inputs))

    assert with_gap
    assert with_gap == without_gap


def test_numbering_does_not_change_the_datamap(monkeypatch, labelled_models, documents, reduced_embeddings):
    """The datamap names each document's topic as it does when the IDs have no gap."""
    names = []
    stand_in = SimpleNamespace(
        create_plot=lambda data_map, labels, **_: (names.append(sorted(set(labels))), None)
    )
    monkeypatch.setattr(datamap, "datamapplot", stand_in, raising=False)
    monkeypatch.setattr(datamap, "HAS_DATAMAPPLOT", True)

    for topic_model in labelled_models:
        topic_model.visualize_document_datamap(
            documents, reduced_embeddings=reduced_embeddings, custom_labels=True
        )

    with_gap, without_gap = names
    assert len(with_gap) > 1
    assert with_gap == without_gap


def test_the_heatmap_compares_the_topics_it_shows(base_topic_model):
    """Asked for the outlier topic and topics 3 and 5, the heatmap shows how similar their own embeddings are."""
    figure = base_topic_model.visualize_heatmap(topics=[-1, 3, 5])

    embeddings = [base_topic_model._topics[topic].embedding for topic in [-1, 3, 5]]
    assert np.allclose(np.array(figure.data[0].z), cosine_similarity(embeddings))


@pytest.mark.parametrize("outliers", [False, True], ids=["a distribution", "probabilities"])
def test_each_bar_of_the_distribution_is_its_own_topic(outliers, base_topic_model):
    """A distribution from `approximate_distribution` has no outlier column, and probabilities from `fit` have one."""
    assert -1 in base_topic_model.topic_sizes_
    topic_ids = base_topic_model._topics.topic_ids(outliers=outliers)
    probabilities = np.zeros(len(topic_ids))
    probabilities[1] = 1.0

    figure = base_topic_model.visualize_distribution(probabilities)

    assert len(figure.data[0].y) == 1
    assert figure.data[0].y[0].startswith(f"<b>Topic {topic_ids[1]}</b>")
