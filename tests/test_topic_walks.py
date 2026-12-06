"""Topics are read by their ID, so reading or drawing every topic takes time linear in the number of topics.

Every compat property, such as `topic_representations_`, walks through all topics to build what it returns.
Read once for each topic, it walks through them once per topic, which takes time quadratic in their number.
"""

import copy
from types import SimpleNamespace

import pytest

from bertopic._save_utils import generate_readme
from bertopic._topics import Topics
from bertopic.plotting import _datamap as datamap


@pytest.fixture
def walks(monkeypatch):
    """Every walk through all topics, recorded by how many topics it walked through."""
    walks = []
    walk = Topics.__iter__

    def recorded(topics):
        walks.append(len(topics))
        return walk(topics)

    monkeypatch.setattr(Topics, "__iter__", recorded)
    return walks


READS = {
    "get_topic": lambda topic_model: topic_model.get_topic(3),
    "get_topic with aspects": lambda topic_model: topic_model.get_topic(3, full=True),
    "get_topic_freq": lambda topic_model: topic_model.get_topic_freq(3),
    "get_representation": lambda topic_model: topic_model.get_representation(3),
}


@pytest.mark.parametrize("read", READS.values(), ids=READS.keys())
def test_reading_one_topic_does_not_walk_through_the_others(read, base_topic_model, walks):
    """A topic is found by its ID, so reading each topic in turn takes time linear in their number."""
    assert read(base_topic_model)
    assert walks == []


@pytest.fixture(scope="module")
def labelled_model(representation_topic_model):
    """The model with an "MMR" aspect, and a custom label on every topic."""
    topic_model = copy.deepcopy(representation_topic_model)
    topic_model.set_topic_labels({topic: f"Label {topic}" for topic in topic_model.topic_sizes_})
    return topic_model


WHOLE_MODEL = {
    "hierarchical_topics": lambda topic_model, documents: topic_model.hierarchical_topics(documents),
    "model card": lambda topic_model, documents: generate_readme(topic_model, "user/model"),
}


@pytest.mark.parametrize("read", WHOLE_MODEL.values(), ids=WHOLE_MODEL.keys())
def test_reading_every_topic_walks_through_them_a_handful_of_times(read, labelled_model, documents, walks):
    """Each topic is read by itself, so the topics are walked through a handful of times, not once per topic."""
    assert len(labelled_model._topics) > 20

    read(labelled_model, documents)

    assert len(walks) < 10


@pytest.fixture(scope="module")
def inputs(labelled_model, documents, classes, reduced_embeddings):
    """What the plots draw, computed before any walk is counted."""
    timestamps = [index % 10 for index in range(len(documents))]
    return dict(
        documents=documents,
        reduced_embeddings=reduced_embeddings,
        hierarchy=labelled_model.hierarchical_topics(documents),
        over_time=labelled_model.topics_over_time(documents, timestamps),
        per_class=labelled_model.topics_per_class(documents, classes=classes),
    )


PLOTS = {
    "barchart": lambda model, custom_labels, **_: model.visualize_barchart(
        top_n_topics=20, custom_labels=custom_labels
    ),
    "heatmap": lambda model, custom_labels, **_: model.visualize_heatmap(custom_labels=custom_labels),
    "topics": lambda model, custom_labels, **_: model.visualize_topics(custom_labels=custom_labels),
    "documents": lambda model, custom_labels, documents, reduced_embeddings, **_: model.visualize_documents(
        documents, reduced_embeddings=reduced_embeddings, custom_labels=custom_labels
    ),
    "datamap": lambda model, custom_labels, documents, reduced_embeddings, **_: (
        model.visualize_document_datamap(
            documents, reduced_embeddings=reduced_embeddings, custom_labels=custom_labels
        )
    ),
    "distribution": lambda model, custom_labels, **_: model.visualize_distribution(
        model.probabilities_[0], min_probability=0, custom_labels=custom_labels
    ),
    "term rank": lambda model, custom_labels, **_: model.visualize_term_rank(custom_labels=custom_labels),
    "topics over time": lambda model, custom_labels, over_time, **_: model.visualize_topics_over_time(
        over_time, custom_labels=custom_labels
    ),
    "topics per class": lambda model, custom_labels, per_class, **_: model.visualize_topics_per_class(
        per_class, custom_labels=custom_labels
    ),
    "hierarchy": lambda model, custom_labels, hierarchy, **_: model.visualize_hierarchy(
        hierarchical_topics=hierarchy, custom_labels=custom_labels
    ),
    "hierarchical documents": lambda model, custom_labels, documents, hierarchy, reduced_embeddings, **_: (
        model.visualize_hierarchical_documents(
            documents, hierarchy, reduced_embeddings=reduced_embeddings, custom_labels=custom_labels
        )
    ),
}


@pytest.mark.parametrize("custom_labels", [False, True, "MMR"])
@pytest.mark.parametrize("plot", PLOTS.values(), ids=PLOTS.keys())
def test_a_plot_walks_through_the_topics_a_handful_of_times(
    plot, custom_labels, labelled_model, inputs, monkeypatch, walks
):
    """A plot names each topic from that topic alone, so it walks through all topics a handful of times."""
    assert len(labelled_model._topics) > 20

    # CI does not install datamapplot, and only the names the datamap is given matter here
    stand_in = SimpleNamespace(create_plot=lambda *_, **__: (None, None))
    monkeypatch.setattr(datamap, "datamapplot", stand_in, raising=False)
    monkeypatch.setattr(datamap, "HAS_DATAMAPPLOT", True)

    plot(labelled_model, custom_labels, **inputs)

    assert len(walks) < 10
