"""Contract tests for the Corpus container.

`Corpus` is the value object that carries documents, embeddings, and assignments
through the pipeline. Text and media are parallel channels: `documents` feeds
c-TF-IDF, `media` holds whatever a row is made of that is not text, and `modality`
says what `media` holds. These tests pin down that contract.
"""

import importlib.util
import logging

import numpy as np
import pytest

from bertopic._corpus import Corpus, Modality


def pillow_available():
    """Check whether Pillow is installed, since it is only in the `vision` extra."""
    try:
        return importlib.util.find_spec("PIL") is not None
    except ImportError:
        return False


def test_documents_are_normalised_to_a_list():
    """A single document may be passed as a bare string during inference."""
    corpus = Corpus(documents="a single document")

    assert corpus.documents == ["a single document"]


def test_numpy_documents_are_converted_to_a_list():
    """Document arrays are accepted and stored as a plain list."""
    corpus = Corpus(documents=np.array(["first", "second"]))

    assert corpus.documents == ["first", "second"]


def test_original_indices_default_to_positions():
    """Without explicit indices each document is identified by its position."""
    corpus = Corpus(documents=["first", "second", "third"])

    assert list(corpus.original_indices) == [0, 1, 2]


def test_mismatched_embeddings_are_rejected():
    """An embedding matrix must carry exactly one row per document."""
    with pytest.raises(ValueError):
        Corpus(documents=["first", "second"], embeddings=np.zeros((3, 8)))


def test_mismatched_topics_are_rejected():
    """Assignments must line up with documents, which the length guard enforces."""
    with pytest.raises(ValueError):
        Corpus(documents=["first", "second"], topics=np.array([0, 1, 2]))

    corpus = Corpus(documents=["first", "second"])
    with pytest.raises(ValueError):
        corpus.topics = np.array([0, 1, 2])


def test_corpus_has_no_probability_or_remapping_state():
    """Probabilities and topic-order machinery live on `Topics`, not `Corpus`."""
    for removed in (
        "probabilities",
        "_zeroshot_labels",
        "has_outliers",
        "has_zeroshot_labels",
        "_outliers",
        "sort_topics_by_frequency",
        "images",
        "get_documents_by_indices",
    ):
        assert not hasattr(Corpus, removed)

    with pytest.raises(TypeError):
        Corpus(documents=["first"]) + Corpus(documents=["second"])


def test_fitted_model_does_not_keep_the_corpus(tmp_path):
    """A fitted model drops the training corpus so it stays lean in memory and in pickle saves."""
    from bertopic import BERTopic
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    topic_model = BERTopic(umap_model=BaseDimensionalityReduction(), hdbscan_model=BaseCluster())
    docs = ["space shuttle nasa launch", "rocket orbit planet", "hockey puck ice game", "team goals match"]
    topic_model.fit(docs, embeddings=np.repeat(np.eye(2, 4), 2, axis=0), y=[0, 0, 1, 1])

    assert not hasattr(topic_model, "_data")
    assert not any(isinstance(value, Corpus) for value in vars(topic_model).values())

    saved = tmp_path / "model.pkl"
    topic_model.save(saved, serialization="pickle", save_embedding_model=False)
    loaded = BERTopic.load(saved)
    assert not hasattr(loaded, "_data")
    assert not any(isinstance(value, Corpus) for value in vars(loaded).values())


@pytest.mark.skipif(not pillow_available(), reason="Pillow not available")
def test_media_may_be_supplied_without_documents(image_paths):
    """Image-only input used to raise in `__post_init__` before any embedding ran."""
    corpus = Corpus(media=image_paths, modality=Modality.IMAGE)

    assert len(corpus) == len(image_paths)
    assert corpus.media == image_paths
    assert corpus.modality == [Modality.IMAGE] * len(image_paths)
    assert not any(corpus.documents)


def test_documents_default_to_the_text_modality():
    """Text rows are their own source, so nothing is stored twice."""
    corpus = Corpus(documents=["first", "second"])

    assert corpus.modality == [Modality.TEXT, Modality.TEXT]
    assert corpus.media == [None, None]


def test_a_single_modality_applies_to_every_row():
    """Most corpora are uniform, so a scalar modality is broadcast."""
    corpus = Corpus(media=["a.png", "b.png", "c.png"], modality=Modality.IMAGE)

    assert corpus.modality == [Modality.IMAGE] * 3


def test_a_row_may_carry_both_text_and_media():
    """An image with a caption is one row with both channels populated."""
    corpus = Corpus(documents=["a cat", "a dog"], media=["cat.png", "dog.png"], modality=Modality.IMAGE)

    assert corpus.documents == ["a cat", "a dog"]
    assert corpus.media == ["cat.png", "dog.png"]
    assert corpus.modality == [Modality.IMAGE, Modality.IMAGE]
    assert all(corpus.documents)


def test_rows_may_each_have_their_own_modality():
    """Unrelated sets of text and images can share a corpus."""
    corpus = Corpus(
        documents=["some text", ""],
        media=[None, "picture.png"],
        modality=[Modality.TEXT, Modality.IMAGE],
    )

    assert corpus.media == [None, "picture.png"]
    assert corpus.modality == [Modality.TEXT, Modality.IMAGE]
    assert len(corpus) == 2


def test_rows_without_text_keep_an_empty_document():
    """The text channel stays addressable until a representation model fills it in."""
    corpus = Corpus(media=["a.png", "b.png"], modality=Modality.IMAGE)

    assert corpus.documents == ["", ""]


def test_selecting_by_index_carries_all_per_row_channels():
    """Slicing preserves every per-row channel, including list targets and empty slices."""
    corpus = Corpus(
        documents=["first", "second", "third"],
        media=["a.png", "b.png", "c.png"],
        modality=Modality.IMAGE,
        topics=[0, 1, 2],
        embeddings=np.arange(12, dtype=float).reshape(3, 4),
        umap_embeddings=np.arange(6, dtype=float).reshape(3, 2),
        y=[10, 20, 30],
        timestamps=[3, 1, 2],
        classes=["x", "y", "z"],
        document_ids=np.array([0, 0, 1]),
    )

    selected = corpus.get_corpus_by_indices([2, 0])

    assert selected.documents == ["first", "third"]
    assert selected.media == ["a.png", "c.png"]
    assert selected.modality == [Modality.IMAGE, Modality.IMAGE]
    assert selected.topics.tolist() == [0, 2]
    assert np.array_equal(selected.embeddings, corpus.embeddings[[0, 2]])
    assert np.array_equal(selected.umap_embeddings, corpus.umap_embeddings[[0, 2]])
    assert selected.y.tolist() == [10, 30]
    assert selected.timestamps.tolist() == [3, 2]
    assert selected.classes.tolist() == ["x", "z"]
    assert selected.original_indices.tolist() == [0, 2]
    assert selected.document_ids.tolist() == [0, 1]

    empty = corpus.get_corpus_by_indices([])
    assert len(empty) == 0
    assert empty.embeddings.shape == (0, 4)
    assert empty.umap_embeddings.shape == (0, 2)
    assert len(empty.topics) == 0
    assert len(empty.y) == 0


def test_sort_by_timestamps_returns_new_sorted_corpus():
    """Sorting by timestamp returns a sorted copy without mutating the original corpus."""
    corpus = Corpus(
        documents=["late", "early", "middle"],
        media=["c.png", "a.png", "b.png"],
        modality=Modality.IMAGE,
        topics=[2, 0, 1],
        timestamps=[30, 10, 20],
        y=[20, 0, 10],
    )

    sorted_corpus = corpus.sort_by_timestamps()

    assert sorted_corpus is not corpus
    assert sorted_corpus.documents == ["early", "middle", "late"]
    assert sorted_corpus.media == ["a.png", "b.png", "c.png"]
    assert sorted_corpus.topics.tolist() == [0, 1, 2]
    assert sorted_corpus.timestamps.tolist() == [10, 20, 30]
    assert sorted_corpus.y.tolist() == [0, 10, 20]
    assert corpus.documents == ["late", "early", "middle"]


def test_selecting_by_topic_carries_both_channels():
    """`get_topic` used to drop image media entirely."""
    corpus = Corpus(
        documents=["first", "second", "third"],
        media=["a.png", "b.png", "c.png"],
        modality=Modality.IMAGE,
        topics=np.array([0, 1, 0]),
    )

    selected = corpus.get_topic(0)

    assert selected.media == ["a.png", "c.png"]
    assert selected.modality == [Modality.IMAGE, Modality.IMAGE]


def test_mismatched_channels_are_rejected_at_construction():
    """A short channel would otherwise be silently truncated by every later zip."""
    with pytest.raises(ValueError):
        Corpus(documents=["first", "second"], media=["only-one.png"], modality=Modality.IMAGE)

    with pytest.raises(ValueError):
        Corpus(documents=["first", "second"], modality=[Modality.TEXT])


def test_mismatched_media_is_rejected():
    """Content is a per-row field, so its length is guarded like the others."""
    corpus = Corpus(documents=["first", "second"])

    with pytest.raises(ValueError):
        corpus.media = ["only one"]


def test_every_row_is_its_own_document_by_default():
    """1.0 fits on whole documents, so the grouping key is the identity."""
    corpus = Corpus(documents=["first", "second", "third"])

    assert list(corpus.document_ids) == [0, 1, 2]
    assert corpus.nr_documents == len(corpus)


def test_rows_may_share_a_document():
    """What a sentence splitter would produce: four rows from two documents.

    Nothing generates this in 1.0. The key exists so that 1.1 can add a splitter without
    a second pass over the data layer.
    """
    corpus = Corpus(
        documents=["first half", "second half", "another one", "and its tail"],
        document_ids=np.array([0, 0, 1, 1]),
    )

    assert corpus.nr_documents == 2
    assert len(corpus) == 4


def test_selecting_by_index_carries_document_ids():
    """Slicing a corpus keeps each row pointing at the document it came from."""
    corpus = Corpus(documents=["a", "b", "c", "d"], document_ids=np.array([0, 0, 1, 1]))

    selected = corpus.get_corpus_by_indices([1, 2])

    assert list(selected.document_ids) == [0, 1]
    assert selected.nr_documents == 2


def test_selecting_by_topic_carries_document_ids():
    corpus = Corpus(
        documents=["a", "b", "c"],
        document_ids=np.array([0, 0, 1]),
        topics=np.array([0, 1, 0]),
    )

    selected = corpus.get_topic(0)

    assert list(selected.document_ids) == [0, 1]


def test_mismatched_document_ids_are_rejected():
    """A grouping key that is not one-per-row would silently misalign every later zip."""
    corpus = Corpus(documents=["first", "second"])

    with pytest.raises(ValueError):
        corpus.document_ids = np.array([0])


def test_candidate_sampling_is_repeatable():
    """Representative documents feed LLM representations, so they must not drift.

    The sampling was unseeded, so every fit chose different candidates and any label
    built from them changed run to run. `random_state` on UMAP does not reach here.
    """
    corpus = Corpus(
        documents=[f"document {index}" for index in range(1000)],
        topics=np.array([0] * 1000),
        embeddings=np.zeros((1000, 4)),
    )

    runs = [corpus.get_topic(0, nr_samples=100).documents for _ in range(3)]

    assert runs[0] == runs[1] == runs[2]


def test_sampling_only_kicks_in_above_the_limit():
    """A topic smaller than `nr_samples` keeps every document, in order."""
    corpus = Corpus(documents=["a", "b", "c"], topics=np.array([0, 0, 0]))

    assert corpus.get_topic(0, nr_samples=100).documents == ["a", "b", "c"]


def test_rows_without_text_can_be_left_out_before_sampling():
    """Only a sample of a topic's media is ever described, so its text is rare among the rows."""
    corpus = Corpus(documents=["a", "", "b", ""], topics=np.array([0, 0, 0, 0]))

    selected = corpus.get_topic(0, with_text=True)

    assert selected.documents == ["a", "b"]
    assert list(selected.original_indices) == [0, 2]


# --------------------------------------------------------------------------------------
# Building a corpus from the public API's media arguments
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argument,expected",
    [
        ("images", Modality.IMAGE),
        ("audio", Modality.AUDIO),
        ("video", Modality.VIDEO),
    ],
)
def test_each_media_argument_tags_its_rows(argument, expected):
    """A row's modality says which encoder it needs and where its source lives."""
    corpus = Corpus.from_inputs(**{argument: ["first", "second"]})

    assert corpus.modality == [expected, expected]
    assert corpus.media == ["first", "second"]
    assert corpus.documents == ["", ""]


def test_code_is_text_rather_than_media():
    """Code is its own surrogate, so c-TF-IDF reads it directly out of `documents`."""
    corpus = Corpus.from_inputs(code=["import os", "def f(): pass"])

    assert corpus.documents == ["import os", "def f(): pass"]
    assert corpus.media == [None, None]
    assert corpus.modality == [Modality.CODE, Modality.CODE]


def test_media_arguments_concatenate():
    """Images beside video is two sets of rows, which is unambiguous by construction."""
    corpus = Corpus.from_inputs(images=["a.png", "b.png"], video=["c.mp4"])

    assert len(corpus) == 3
    assert corpus.modality == [Modality.IMAGE, Modality.IMAGE, Modality.VIDEO]
    assert corpus.media == ["a.png", "b.png", "c.mp4"]


def test_documents_describe_a_single_media_set():
    """A captioned image is one row with both channels filled, as it has always been."""
    corpus = Corpus.from_inputs(documents=["a cat", "a dog"], images=["c.png", "d.png"])

    assert len(corpus) == 2
    assert corpus.documents == ["a cat", "a dog"]
    assert corpus.media == ["c.png", "d.png"]
    assert corpus.modality == [Modality.IMAGE, Modality.IMAGE]


def test_unrelated_documents_and_media_become_separate_rows():
    """Independent text beside independent media is the point of accepting both."""
    corpus = Corpus.from_inputs(documents=["d"] * 5, images=["i.png"] * 3)

    assert len(corpus) == 8
    assert corpus.modality == [Modality.IMAGE] * 3 + [Modality.TEXT] * 5
    assert corpus.media == ["i.png"] * 3 + [None] * 5
    assert corpus.documents == [""] * 3 + ["d"] * 5


def test_documents_pair_across_several_media_sets_when_the_total_matches():
    """Pairing counts every media row, so captions may describe a mixed set at once."""
    corpus = Corpus.from_inputs(
        documents=["a cat", "a bark", "a meow"], images=["c.png"], audio=["b.wav", "m.wav"]
    )

    assert len(corpus) == 3
    assert corpus.modality == [Modality.IMAGE, Modality.AUDIO, Modality.AUDIO]
    assert corpus.documents == ["a cat", "a bark", "a meow"]


def test_pairing_is_announced(caplog):
    """Equal counts are read as pairs, so the inference has to be visible in the log."""
    with caplog.at_level(logging.INFO, logger="BERTopic"):
        Corpus.from_inputs(documents=["a cat", "a dog"], images=["c.png", "d.png"])

    assert "Pairing 2 documents with 2 media rows" in caplog.text


def test_text_only_input_is_unchanged():
    """The overwhelmingly common case still produces plain text rows."""
    corpus = Corpus.from_inputs(documents=["first", "second"])

    assert corpus.documents == ["first", "second"]
    assert corpus.modality == [Modality.TEXT, Modality.TEXT]
