"""Specification for `bertopic._topics`: topic ID and probability mapping.

These tests deliberately avoid the BERTopic pipeline. They build `Topics` objects
directly so the mapping layer can be pinned down exactly and run in milliseconds,
which makes them the fast inner loop while the prediction store is rewritten.

The convention being specified is:

    Column `j` of a probability matrix always corresponds to topic `topic_ids()[j]`.

So the matrix is always `(nr_documents, len(topic_ids()))` and the outlier column
exists exactly when the outlier topic does. Producers normalise at their own
boundary: HDBSCAN derives its outlier column as `1 - sum(row)`, while a cluster
model that represents outliers natively passes its column straight through.
Nothing downstream needs to know which of the two happened.

Tests marked `xfail(strict=True)` describe behaviour that is not correct yet. The
strict marker means the suite fails if they start passing silently, so the unit
that fixes them has to remove the marker deliberately.
"""

import re

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from bertopic._corpus import Corpus, Modality
from bertopic._save_utils import migrate_topics_pre_0_17_4
from bertopic._topics import (
    Media,
    Keywords,
    Label,
    StructuredJSON,
    Topic,
    TopicHierarchy,
    TopicMapping,
    Topics,
    TopicType,
)


def build_topics(counts: dict[int, int], probabilities: np.ndarray | None = None) -> Topics:
    """Build a Topics collection with known IDs, document counts, and data matrices.

    Each topic is given an embedding and c-TF-IDF row filled with `topic_id + 10`, so
    that after a remapping it is obvious which original topic a given topic came from.
    The offset keeps every value non-zero, which matters because sparse rows that are
    entirely zero are not round-tripped faithfully.

    Arguments:
        counts: How many documents to assign to each topic ID.
        probabilities: Optional matrix whose column `j` corresponds to `sorted(counts)[j]`.

    Returns:
        A Topics collection ready to be remapped, merged, or deleted from.
    """
    predictions = []
    for topic_id, count in counts.items():
        predictions.extend([topic_id] * count)

    topics = Topics().initialize(predictions)
    sorted_ids = sorted(topics.topic_ids())

    topics.set_data(
        embeddings=np.array([[topic_id + 10.0] * 3 for topic_id in sorted_ids]),
        c_tf_idf=csr_matrix(np.array([[topic_id + 10.0] * 4 for topic_id in sorted_ids])),
    )

    if probabilities is not None:
        topics.probabilities = probabilities

    return topics


def make_probabilities(mass_per_topic: dict[int, float], nr_documents: int) -> np.ndarray:
    """Build a probability matrix following the column-per-topic convention.

    Every document is given the same distribution so that a remapping can be verified
    by reading a single row.

    Arguments:
        mass_per_topic: Probability mass per topic ID. Column `j` holds `sorted(keys)[j]`.
        nr_documents: The number of identical rows to create.
    """
    columns = [mass_per_topic[topic_id] for topic_id in sorted(mass_per_topic)]
    return np.array([columns] * nr_documents)


# --------------------------------------------------------------------------------------
# Reordering by frequency
# --------------------------------------------------------------------------------------


def test_sort_by_frequency_orders_topics_by_document_count():
    """The most frequent topic becomes topic 0, the next becomes topic 1, and so on."""
    topics = build_topics({-1: 5, 0: 2, 1: 8, 2: 4})
    topics.sort_by_frequency()

    assert topics.frequencies() == {-1: 5, 0: 8, 1: 4, 2: 2}


def test_sort_by_frequency_keeps_the_outlier_at_minus_one():
    """The outlier topic keeps ID -1 regardless of how many documents it holds."""
    topics = build_topics({-1: 99, 0: 2, 1: 8})
    topics.sort_by_frequency()

    assert topics.topic_ids() == [-1, 0, 1]
    assert topics[-1].nr_documents == 99
    assert topics[-1].topic_type == TopicType.OUTLIER


def test_sort_by_frequency_works_without_an_outlier():
    """Models that never produce outliers are numbered from 0 with no gap."""
    topics = build_topics({0: 2, 1: 8, 2: 4})
    topics.sort_by_frequency()

    assert topics.topic_ids() == [0, 1, 2]
    assert topics.frequencies() == {0: 8, 1: 4, 2: 2}


def test_sort_by_frequency_moves_topic_data_with_the_topic():
    """Embeddings and c-TF-IDF rows follow their topic to its new ID."""
    topics = build_topics({-1: 5, 0: 2, 1: 8, 2: 4})
    topics.sort_by_frequency()

    # Original topic 1 was the largest, so it becomes topic 0 and brings its data along
    assert list(topics[0].embedding) == [11.0, 11.0, 11.0]
    assert topics[0].c_tf_idf.toarray().tolist() == [[11.0] * 4]

    # Original topic 0 was the smallest, so it lands last
    assert list(topics[2].embedding) == [10.0, 10.0, 10.0]


def test_sort_by_frequency_remaps_predictions():
    """Document assignments are expressed in the new topic IDs."""
    topics = build_topics({-1: 2, 0: 1, 1: 3})
    topics.sort_by_frequency()

    # Original topic 1 had the most documents so it becomes 0, and original 0 becomes 1
    assert topics.predictions == [-1, -1, 1, 0, 0, 0]


def test_sort_by_frequency_records_the_cumulative_mapping():
    """The mapping records where each original topic ended up."""
    topics = build_topics({-1: 5, 0: 2, 1: 8, 2: 4})
    topics.sort_by_frequency()

    assert topics.get_mappings() == {-1: -1, 1: 0, 2: 1, 0: 2}


def test_reordering_permutes_probability_columns():
    """Reordering topics permutes the columns without losing or duplicating mass."""
    probabilities = make_probabilities({-1: 0.1, 0: 0.2, 1: 0.6, 2: 0.1}, nr_documents=19)
    topics = build_topics({-1: 5, 0: 2, 1: 8, 2: 4}, probabilities)
    topics.sort_by_frequency()

    # Original topic 1 becomes 0, original 2 becomes 1, original 0 becomes 2
    assert topics.probabilities[0].tolist() == pytest.approx([0.1, 0.6, 0.1, 0.2])


def test_reordering_preserves_total_probability_mass():
    """A permutation cannot change how much mass a document carries."""
    probabilities = make_probabilities({-1: 0.1, 0: 0.2, 1: 0.6, 2: 0.1}, nr_documents=19)
    topics = build_topics({-1: 5, 0: 2, 1: 8, 2: 4}, probabilities)
    topics.sort_by_frequency()

    assert topics.probabilities[0].sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# Probability matrix shape
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "counts",
    [
        {-1: 5, 0: 2, 1: 8, 2: 4},
        {0: 2, 1: 8, 2: 4},
        {-1: 5, 0: 2},
    ],
    ids=["with_outlier", "without_outlier", "single_topic"],
)
def test_probability_matrix_has_one_column_per_topic(counts):
    """The matrix carries a column for every topic, outlier included when present."""
    probabilities = make_probabilities(
        {topic_id: 0.25 for topic_id in counts}, nr_documents=sum(counts.values())
    )
    topics = build_topics(counts, probabilities)
    topics.sort_by_frequency()

    assert topics.probabilities.shape[1] == len(topics.topic_ids())


def test_one_dimensional_probabilities_are_returned_unchanged():
    """With `calculate_probabilities=False` there is one value per document, not a matrix."""
    topics = build_topics({-1: 2, 0: 3}, np.array([0.4, 0.5, 0.6, 0.7, 0.8]))
    topics.sort_by_frequency()

    assert topics.probabilities.tolist() == pytest.approx([0.4, 0.5, 0.6, 0.7, 0.8])


# --------------------------------------------------------------------------------------
# Zero-shot ordering
# --------------------------------------------------------------------------------------


def test_zeroshot_topics_are_placed_before_clustered_topics():
    """Zero-shot topics take IDs 0..n in their original order, clustered topics follow."""
    predictions = [0] * 1 + [1] * 5 + [2] * 2 + [3] * 9 + [4] * 5
    topics = Topics().initialize(predictions, zeroshot_labels=["alpha", "beta"])
    topics.sort_by_frequency()

    # Zero-shot topics keep their order even though topic 0 holds the fewest documents,
    # while the clustered topics 2, 3 and 4 are sorted by frequency behind them
    assert topics.get_mappings() == {0: 0, 1: 1, 3: 2, 4: 3, 2: 4}
    assert topics.names[0] == "alpha"
    assert topics.names[1] == "beta"


def test_zeroshot_only_model_keeps_every_topic_in_label_order():
    """With no clustered topics the zero-shot order is the final order."""
    topics = Topics().initialize([0] * 1 + [1] * 7, zeroshot_labels=["alpha", "beta"])
    topics.sort_by_frequency()

    assert topics.get_mappings() == {0: 0, 1: 1}
    assert [topics[topic_id].topic_type for topic_id in topics.topic_ids()] == [
        TopicType.ZERO_SHOT,
        TopicType.ZERO_SHOT,
    ]


def test_clustered_only_model_is_sorted_purely_by_frequency():
    """Without zero-shot labels every topic is ordered by document count."""
    topics = Topics().initialize([0] * 1 + [1] * 7 + [2] * 3)
    topics.sort_by_frequency()

    assert topics.get_mappings() == {1: 0, 2: 1, 0: 2}


def test_zeroshot_topics_survive_alongside_an_outlier():
    """The outlier stays at -1 and does not consume a zero-shot slot."""
    predictions = [-1] * 4 + [0] * 2 + [1] * 6 + [2] * 3
    topics = Topics().initialize(predictions, zeroshot_labels=["alpha", "beta"])
    topics.sort_by_frequency()

    assert topics.topic_ids() == [-1, 0, 1, 2]
    assert topics[-1].topic_type == TopicType.OUTLIER
    assert topics.get_mappings() == {-1: -1, 0: 0, 1: 1, 2: 2}


# --------------------------------------------------------------------------------------
# Merging
# --------------------------------------------------------------------------------------


def test_merge_keeps_a_zeroshot_name_unless_merged_with_a_clustered_topic():
    """A topic that stays zero-shot keeps the name the user gave it."""
    topics = Topics().initialize([0] * 2 + [1] * 3 + [2] * 4, zeroshot_labels=["alpha", "beta"])
    topics.merge({0: 0, 1: 1, 2: 1})

    assert topics.names[0] == "alpha"
    assert topics[1].topic_type == TopicType.NORMAL
    assert topics.names[1] != "beta"


def test_merge_sums_document_counts():
    """A merged topic holds every document of the topics it absorbed."""
    topics = build_topics({-1: 5, 0: 8, 1: 4, 2: 2})
    topics.merge({-1: -1, 0: 0, 1: 0, 2: 1})

    assert topics.topic_ids() == [-1, 0, 1]
    assert topics.frequencies() == {-1: 5, 0: 12, 1: 2}


def test_merge_averages_embeddings_weighted_by_document_count():
    """The merged embedding is a document-count weighted average of its parts."""
    topics = Topics().initialize([0] * 8 + [1] * 2)
    topics.set_data(embeddings=np.array([[10.0, 0.0], [0.0, 20.0]]))
    topics.merge({0: 0, 1: 0})

    # 8/10 of topic 0 plus 2/10 of topic 1
    assert topics[0].embedding.tolist() == pytest.approx([8.0, 4.0])


def test_merge_keeps_topics_that_hold_no_documents():
    """A complete mapping carries zero-document topics through a merge.

    This is what `_reduce_to_n_topics` and `_auto_reduce_topics` now guarantee by
    building their mapping from `topic_ids()` rather than from document assignments.
    """
    topics = build_topics({0: 8, 1: 4, 2: 2})
    topics[2].nr_documents = 0
    topics.merge({0: 0, 1: 1, 2: 1})

    assert topics.topic_ids() == [0, 1]
    assert topics.frequencies() == {0: 8, 1: 4}


def test_merge_composes_with_an_earlier_reordering():
    """The cumulative mapping tracks original topics through both operations."""
    topics = build_topics({-1: 5, 0: 2, 1: 8, 2: 4})
    topics.sort_by_frequency()
    topics.merge({-1: -1, 0: 0, 1: 0, 2: 1})

    # Original 1 and 2 were sorted to 0 and 1, then merged together into 0
    assert topics.get_mappings() == {-1: -1, 1: 0, 2: 0, 0: 1}


def test_merge_sums_probability_columns():
    """Merging topics adds their probability mass together rather than discarding it."""
    probabilities = make_probabilities({-1: 0.1, 0: 0.2, 1: 0.6, 2: 0.1}, nr_documents=19)
    topics = build_topics({-1: 5, 0: 8, 1: 4, 2: 2}, probabilities)
    topics.merge({-1: -1, 0: 0, 1: 0, 2: 1})

    # Topics 0 and 1 merge, so their 0.2 and 0.6 combine into a single 0.8 column
    assert topics.probabilities[0].tolist() == pytest.approx([0.1, 0.8, 0.1])


def test_merge_handles_topics_with_no_documents():
    """Merging topics that hold no documents falls back to equal weighting."""
    topics = Topics().initialize([0, 1])
    topics.set_data(embeddings=np.array([[10.0, 0.0], [0.0, 20.0]]))
    topics[0].nr_documents = 0
    topics[1].nr_documents = 0
    topics.merge({0: 0, 1: 0})

    assert topics[0].embedding.tolist() == pytest.approx([5.0, 10.0])


def test_merge_handles_topics_without_embeddings():
    """Merging works even when no embeddings were ever computed."""
    topics = Topics().initialize([0] * 8 + [1] * 2)
    topics.merge({0: 0, 1: 0})

    assert topics[0].nr_documents == 10
    assert topics[0].embedding.size == 0


def test_a_topic_that_is_not_merged_keeps_its_custom_label():
    """Only topics moved onto the same ID are rebuilt, so a topic that moves alone keeps what it holds."""
    topics = build_topics({0: 8, 1: 4, 2: 2})
    topics[2].custom_label = "Pets"

    topics.merge({0: 0, 1: 0, 2: 1})

    assert topics[1].custom_label == "Pets"


def test_merging_the_outlier_into_a_topic_makes_it_a_normal_topic():
    """Merging the outliers into topic 1 gives topic 1 their documents, rather than topic 1 to the outliers."""
    topics = build_topics({-1: 5, 0: 8, 1: 2})

    topics.merge({-1: 1, 0: 0, 1: 1})
    topics.check()

    assert topics.topic_ids() == [0, 1]
    assert topics[1].topic_type == TopicType.NORMAL
    assert topics[1].nr_documents == 7


# --------------------------------------------------------------------------------------
# Deleting
# --------------------------------------------------------------------------------------


def test_delete_moves_documents_to_the_outlier():
    """Deleted topics hand their documents to the outlier topic."""
    topics = build_topics({-1: 5, 0: 8, 1: 4, 2: 2})
    topics.delete([2])

    assert topics.topic_ids() == [-1, 0, 1]
    assert topics[-1].nr_documents == 7
    assert set(topics.predictions) == {-1, 0, 1}


def test_delete_creates_an_outlier_topic_when_none_exists():
    """Deleting from a model without outliers introduces topic -1."""
    topics = build_topics({0: 8, 1: 4, 2: 2})
    topics.delete([2])

    assert -1 in topics.topic_ids()
    assert topics[-1].nr_documents == 2
    assert topics[-1].topic_type == TopicType.OUTLIER


def test_deleting_several_topics_merges_them_into_a_new_outlier():
    """Without an outlier topic, the deleted topics become it, as any topics moved onto one ID do."""
    topics = build_topics({0: 8, 1: 4, 2: 2})
    topics.set_data(representations={"Main": {1: Keywords([("cat", 0.9)]), 2: Keywords([("dog", 0.9)])}})

    topics.delete([1, 2])

    # Topic 1 holds twice the documents of topic 2, so it weighs twice as much and gives the keywords
    assert topics[-1].embedding.tolist() == pytest.approx([(2 * 11.0 + 12.0) / 3] * 3)
    assert topics[-1].representations["Main"].words == ["cat"]
    topics.check()


def test_delete_accepts_a_single_topic_id():
    """A bare integer is treated the same as a one-element list."""
    topics = build_topics({-1: 5, 0: 8, 1: 4})
    topics.delete(1)

    assert topics.topic_ids() == [-1, 0]
    assert topics[-1].nr_documents == 9


def test_delete_sums_probability_mass_into_the_outlier():
    """A deleted topic's probability mass moves to the outlier, mirroring its documents."""
    probabilities = make_probabilities({-1: 0.1, 0: 0.2, 1: 0.6, 2: 0.1}, nr_documents=19)
    topics = build_topics({-1: 5, 0: 8, 1: 4, 2: 2}, probabilities)
    topics.delete([2])

    # Topic 2's 0.1 is added to the outlier's existing 0.1
    assert topics.probabilities[0].tolist() == pytest.approx([0.2, 0.2, 0.6])


# --------------------------------------------------------------------------------------
# Assigning rows
# --------------------------------------------------------------------------------------


def test_assign_adds_and_removes_topics_by_the_rows_that_point_at_them():
    """A new ID gets a topic, and a topic left without rows goes, its clusters becoming outliers."""
    topics = build_topics({0: 3, 1: 2})

    topics.assign([0, 0, 2, 2, 2])

    assert topics.topic_ids() == [0, 2]
    assert topics.frequencies() == {0: 2, 2: 3}
    assert topics.map_predictions([1]) == [-1]


# --------------------------------------------------------------------------------------
# TopicMapping
# --------------------------------------------------------------------------------------


def test_mapping_composes_successive_operations():
    """Applying two mappings records the original to current relationship, not the last step."""
    mapping = TopicMapping()
    mapping.apply({0: 2, 1: 0, 2: 1})
    mapping.apply({0: 0, 1: 1, 2: 0})

    # Original 0 went to 2 then to 0, original 1 went to 0 then stayed, original 2 went to 1 then 1
    assert mapping.map(0) == 0
    assert mapping.map(1) == 0
    assert mapping.map(2) == 1


def test_unknown_topic_ids_map_to_themselves():
    """An ID that was never mapped passes through untouched."""
    mapping = TopicMapping()
    mapping.apply({0: 1, 1: 0})

    assert mapping.map(99) == 99


def test_mapping_rejects_an_incomplete_new_mapping():
    """Omitting a current topic is a caller bug, and is reported as one.

    `_reduce_to_n_topics` used to build its mapping by zipping over documents, so a topic
    holding no documents never appeared in it and the composition died on an opaque
    `KeyError`. Callers now build from `topic_ids()`; this guards that from regressing.
    """
    mapping = TopicMapping()
    mapping.apply({0: 0, 1: 1, 2: 2})

    with pytest.raises(ValueError, match=r"missing topics \[2\]"):
        mapping.apply({0: 0, 1: 1})


# --------------------------------------------------------------------------------------
# Representations
# --------------------------------------------------------------------------------------


def test_keywords_carry_their_own_scores():
    """Keywords are the one representation that ranks the words within a topic."""
    keywords = Keywords(data=[("cat", 0.8), ("dog", 0.4)])

    assert keywords.words == ["cat", "dog"]
    assert keywords.scores == [0.8, 0.4]
    assert keywords.word_scores == [("cat", 0.8), ("dog", 0.4)]


@pytest.mark.parametrize(
    "representation,expected_words",
    [
        (Label(data="animals"), ["animals"]),
        (StructuredJSON(data={"topic": "animals", "theme": "pets"}), ["animals", "pets"]),
        (Media(captions=["a cat", "a dog"]), ["a cat", "a dog"]),
    ],
)
def test_representations_without_scores_weight_every_word_equally(representation, expected_words):
    """`words` reads any representation as text, and `scores` is what ranks those words.

    Only keywords rank them. Everything else names the topic, so each word counts the same
    and `word_scores` is what `get_topic` hands back.
    """
    assert representation.words == expected_words
    assert representation.scores == [1.0] * len(expected_words)
    assert representation.word_scores == [(word, 1.0) for word in expected_words]


def test_a_representation_with_no_text_view_has_no_scores():
    """Scores follow words, so a payload with no text view yields neither."""
    media = Media(summaries={Modality.IMAGE: "collage"})

    assert media.words == []
    assert media.word_scores == []


def test_media_has_no_words_until_it_is_described():
    """A representation may hold a modality that has no text view yet."""
    media = Media(summaries={Modality.IMAGE: "collage"})

    assert media.words == []
    assert str(media) == "No captions available"


def test_described_media_exposes_its_captions_as_words():
    """Once converted, the captions are the representation's text view."""
    media = Media(captions=["a cat", "a dog"])

    assert media.words == ["a cat", "a dog"]


def test_the_collage_is_the_image_summary():
    """A collage stands for a topic's images, as a frame sheet does for video and a montage for audio."""
    media = Media(summaries={Modality.IMAGE: "collage", Modality.AUDIO: b"RIFF"})

    assert media.collage == "collage"
    assert Media().collage is None


def test_media_round_trips_captions_and_paths_but_not_what_is_in_memory():
    """Paths point at media already on disk; media in memory is regenerated by the model."""
    media = Media(
        items={Modality.IMAGE: ["a.png"], Modality.AUDIO: [np.zeros(3)]},
        summaries={Modality.IMAGE: "collage"},
        captions=["a cat"],
    )

    restored = Media.from_dict(media.to_dict())

    assert restored.captions == ["a cat"]
    assert restored.items == {Modality.IMAGE: ["a.png"]}
    assert restored.summaries == {}


def test_media_keeps_each_modality_apart():
    """A topic of photographs and voice notes is one representation carrying both."""
    media = Media(items={Modality.IMAGE: ["a.png"], Modality.AUDIO: ["b.wav"]})

    assert media.images == ["a.png"]
    assert media.items[Modality.AUDIO] == ["b.wav"]


def test_a_topic_carries_an_image_representation_alongside_its_keywords():
    """Visual output is an aspect like any other, not a special case."""
    topics = build_topics({0: 4})
    media = Media(summaries={Modality.IMAGE: "collage"}, captions=["a cat"])
    topics.set_data(representations={"Media": {0: media}})

    assert topics[0].representations["Media"].words == ["a cat"]


# --------------------------------------------------------------------------------------
# Serialisation round-trips
# --------------------------------------------------------------------------------------


def test_round_trip_preserves_topics_and_mapping():
    """A Topics collection survives serialisation without losing structure."""
    topics = build_topics({-1: 5, 0: 8, 1: 4})
    topics.set_data(representations={"Main": {-1: Keywords([("noise", 0.1)]), 0: Keywords([("car", 0.9)])}})
    topics.sort_by_frequency()

    restored = Topics.from_dict(topics.to_dict(full=True))

    assert restored.topic_ids() == topics.topic_ids()
    assert restored.frequencies() == topics.frequencies()
    assert restored.predictions == topics.predictions
    assert restored.get_mappings() == topics.get_mappings()
    assert restored[0].representations["Main"].words == topics[0].representations["Main"].words


def test_full_round_trip_preserves_data_matrices():
    """Embeddings and c-TF-IDF survive a full round-trip, which is what `copy()` relies on."""
    topics = build_topics({-1: 5, 0: 8, 1: 4})

    restored = Topics.from_dict(topics.to_dict(full=True))

    assert restored[0].embedding.tolist() == topics[0].embedding.tolist()
    assert restored[0].c_tf_idf.toarray().tolist() == topics[0].c_tf_idf.toarray().tolist()


def test_disk_round_trip_omits_data_matrices():
    """The disk format deliberately leaves out the large arrays."""
    topics = build_topics({-1: 5, 0: 8, 1: 4})

    restored = Topics.from_dict(topics.to_dict(full=False))

    assert restored.topic_ids() == topics.topic_ids()
    assert restored[0].embedding.size == 0


def test_round_trip_keeps_custom_labels_apart_from_zeroshot_labels():
    """Custom labels and zero-shot labels are saved under their own keys."""
    topics = Topics().initialize([0] * 3 + [1] * 2, zeroshot_labels=["Pets"])
    topics[0].custom_label = "Animals"
    topics[1].custom_label = "Other"

    restored = Topics.from_dict(topics.to_dict())

    assert [topic.zeroshot_label for topic in restored] == ["Pets", None]
    assert [topic.custom_label for topic in restored] == ["Animals", "Other"]


def test_round_trip_preserves_the_width_of_an_all_zero_c_tf_idf_row():
    """A topic whose c-TF-IDF is entirely zero keeps its column count.

    Losing the width here means `Topics.c_tf_idf` can no longer stack the topics after a save and load.
    """
    topics = Topics().initialize([0] * 4 + [1] * 3)
    topics.set_data(c_tf_idf=csr_matrix(np.array([[1.0, 2.0], [0.0, 0.0]])))

    restored = Topics.from_dict(topics.to_dict(full=True))

    assert restored[1].c_tf_idf.shape == (1, 2)
    assert restored.c_tf_idf.shape == (2, 2)


def test_round_trip_preserves_history():
    """History entries are JSON-safe, survive serialization, and default to empty when absent."""
    import json

    topics = build_topics({-1: 2, 0: 4, 1: 3})
    topics.record("fit", {"nr_documents": np.int64(9), "flag": np.bool_(True), "model": object()})
    topics.record("merge_topics", {"topics_to_merge": np.array([0, 1]), "range": (1, 2), "map": {0: 1}})
    assert topics.history[0] == {
        "action": "fit",
        "params": {"nr_documents": 9, "flag": True, "model": "object"},
        "nr_topics": 2,
        "nr_outliers": 2,
    }
    assert topics.history[1]["params"] == {"topics_to_merge": [0, 1], "range": [1, 2], "map": {"0": 1}}
    assert json.loads(json.dumps(topics.history)) == topics.history

    for full in (False, True):
        restored = Topics.from_dict(topics.to_dict(full=full))
        assert restored.history == topics.history

    subset = topics.get_topics([0])
    subset.history[0]["params"]["nr_documents"] = 999
    assert topics.history[0]["params"]["nr_documents"] == 9

    without_history = topics.to_dict(full=False)
    del without_history["history"]
    assert Topics.from_dict(without_history).history == []


def test_hierarchy_round_trip_preserves_node_data():
    """Hierarchy nodes keep their embeddings and c-TF-IDF through serialisation."""
    hierarchy = TopicHierarchy(n_leaves=1)
    hierarchy.nodes[0] = Topic(
        id=0,
        embedding=np.array([1.0, 2.0, 3.0]),
        c_tf_idf=csr_matrix(np.array([[1.0, 2.0]])),
        nr_documents=4,
    )

    restored = TopicHierarchy.from_dict(hierarchy.to_dict())

    assert restored.nodes[0].embedding.tolist() == [1.0, 2.0, 3.0]


def old_save(topic_labels: dict[str, str]) -> dict:
    """A topics.json as 0.17.4 and earlier wrote it: the outliers and one topic of pets."""
    return {
        "topic_representations": {"-1": [["the", 0.1], ["of", 0.1]], "0": [["cat", 0.9], ["dog", 0.8]]},
        "topics": [-1, 0, 0],
        "topic_sizes": {"-1": 1, "0": 2},
        "topic_labels": topic_labels,
        "custom_labels": None,
        "_outliers": 1,
    }


def test_labels_an_old_save_generated_stay_derived():
    """0.17 saved every label, so one the keywords produce anyway was never set by a user."""
    topics = migrate_topics_pre_0_17_4(old_save({"-1": "-1_the_of", "0": "0_cat_dog"}))

    assert topics.custom_labels is None
    assert [topic.name for topic in topics] == ["-1_the_of", "0_cat_dog"]


@pytest.mark.xfail(strict=True, raises=ValueError, reason="the migration reads the last row as the mapping")
def test_an_old_save_of_a_reduced_model_keeps_every_rule():
    """0.17 kept a row per original topic, with its ID after each step, so the last column is the mapping."""
    save = old_save({"-1": "-1_the_of", "0": "0_cat_dog"})

    # Original topic 1 was merged into topic 0
    save["topic_mapper"] = [[-1, -1, -1], [0, 0, 0], [1, 1, 0]]

    migrate_topics_pre_0_17_4(save).check()


def test_the_custom_labels_of_an_old_save_stay_custom():
    """An old save keeps its custom labels in topic order, with names for the topics nobody labelled."""
    save = old_save({"-1": "-1_the_of", "0": "0_cat_dog"})
    save["custom_labels"] = ["-1_the_of", "Pets"]

    topics = migrate_topics_pre_0_17_4(save)

    assert [topic.name for topic in topics] == ["-1_the_of", "0_cat_dog"]
    assert topics.custom_labels == {-1: "-1_the_of", 0: "Pets"}


def test_a_label_the_keywords_would_not_generate_is_kept():
    """A zero-shot topic is named after its zero-shot label rather than its keywords."""
    topics = migrate_topics_pre_0_17_4(old_save({"-1": "-1_the_of", "0": "Pets"}))

    assert [topic.name for topic in topics] == ["-1_the_of", "Pets"]


# --------------------------------------------------------------------------------------
# Target design: a single store of document assignments
# --------------------------------------------------------------------------------------


def test_corpus_cannot_remap_assignments_itself():
    """Assignments have one owner: `Topics` decides them, `Corpus` only carries them.

    The two used to be kept in step by hand at nine call sites, with probability
    remapping implemented twice under contradicting semantics — one summing on merge,
    the other overwriting. `Corpus` no longer has the machinery to remap anything, which
    is what makes them unable to disagree.
    """
    assert not hasattr(Corpus, "map_topics")
    assert not hasattr(Corpus, "map_probabilities")
    assert not hasattr(Corpus, "map_topics_and_probabilities")


def test_topics_keeps_rows_and_probabilities_consistent_through_a_merge():
    """Every mutation moves the rows with the topics, in one step."""
    probabilities = make_probabilities({-1: 0.1, 0: 0.2, 1: 0.6, 2: 0.1}, nr_documents=19)
    topics = build_topics({-1: 5, 0: 8, 1: 4, 2: 2}, probabilities)

    topics.merge({-1: -1, 0: 0, 1: 0, 2: 1})

    assert set(topics.predictions) <= set(topics.topic_ids())
    assert topics.probabilities.shape == (19, len(topics.topic_ids()))
    assert topics.probabilities[0].sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# The rules every operation keeps
# --------------------------------------------------------------------------------------


def consistent_topics() -> Topics:
    """Topics with an outlier, data matrices and probabilities, which keep every rule."""
    probabilities = make_probabilities({-1: 0.1, 0: 0.2, 1: 0.6, 2: 0.1}, nr_documents=19)
    return build_topics({-1: 5, 0: 8, 1: 4, 2: 2}, probabilities)


def test_topics_that_keep_every_rule_pass_the_check():
    """The check stays silent on consistent topics, gaps in their IDs included."""
    consistent_topics().check()
    build_topics({-1: 2, 0: 3, 2: 4, 5: 1}).check()


@pytest.mark.parametrize(
    ("rule", "break_rule"),
    [
        (
            "topic IDs are plain ints",
            lambda topics: setattr(topics, "predictions", list(np.array(topics.predictions))),
        ),
        ("every prediction is a known topic", lambda topics: topics.topics.pop(2)),
        ("topic sizes match the predictions", lambda topics: setattr(topics[0], "nr_documents", 9)),
        ("only topic -1 is the outlier", lambda topics: setattr(topics[0], "topic_type", TopicType.OUTLIER)),
        ("the cluster mapping points at known topics", lambda topics: topics.mapping.apply({1: 7})),
        (
            "c-TF-IDF rows share one width",
            lambda topics: setattr(topics[0], "c_tf_idf", csr_matrix(np.ones((1, 5)))),
        ),
        ("embeddings share one shape", lambda topics: setattr(topics[0], "embedding", np.ones(2))),
        (
            "one probability row per prediction",
            lambda topics: setattr(topics, "probabilities", topics.probabilities[1:]),
        ),
        (
            "one probability column per topic",
            lambda topics: setattr(topics, "probabilities", topics.probabilities[:, 1:]),
        ),
    ],
)
def test_the_check_names_each_rule_that_is_broken(rule, break_rule):
    """Each rule catches its own breakage, so a check that passes means something."""
    topics = consistent_topics()
    break_rule(topics)

    with pytest.raises(ValueError, match=re.escape(rule)):
        topics.check()


@pytest.mark.parametrize(
    "operations",
    [
        [("delete", [2]), ("merge", {-1: -1, 0: 0, 1: 0})],
        [("delete", [2]), ("delete", [1])],
        [("merge", {-1: -1, 0: 0, 1: 0, 2: 1}), ("sort_by_frequency",)],
        [("sort_by_frequency",), ("delete", [0]), ("sort_by_frequency",)],
        [("remap", {-1: -1, 0: 2, 1: 0, 2: 1}), ("merge", {-1: -1, 0: 0, 1: 1, 2: 1})],
    ],
    ids=["delete, then merge", "delete twice", "merge, then sort", "sort, delete, sort", "remap, then merge"],
)
def test_a_sequence_of_operations_keeps_every_rule(operations):
    """However operations are combined, the topics they leave behind stay consistent."""
    topics = consistent_topics()

    for name, *arguments in operations:
        getattr(topics, name)(*arguments)
        topics.check()


def test_deleting_from_topics_without_an_outlier_keeps_every_rule():
    """Deleting creates the outlier topic, and its probability column with it."""
    probabilities = make_probabilities({0: 0.2, 1: 0.7, 2: 0.1}, nr_documents=14)
    topics = build_topics({0: 8, 1: 4, 2: 2}, probabilities)

    topics.delete([2])

    topics.check()


def test_merging_similar_topics_keeps_every_rule():
    """Merging in another collection adds its rows and drops the probabilities, which fit neither's topics."""
    topics = consistent_topics()

    topics.merge_similar(consistent_topics())

    topics.check()
    assert topics.probabilities is None


# --------------------------------------------------------------------------------------
# get_topic_info columns
# --------------------------------------------------------------------------------------


def test_representation_is_the_whole_word_list():
    """0.17 returned every word; a `str(...)` here silently truncated to the top five."""
    topics = build_topics({0: 4})
    words = [(f"word{index}", 1.0 - index / 100) for index in range(10)]
    topics.set_data(representations={"Main": {0: Keywords(data=words)}})

    info = topics[0].to_info_dict()

    assert info["Representation"] == [f"word{index}" for index in range(10)]


def test_aspect_columns_are_word_lists_too():
    """An aspect had the same bug, and `str(rep)` was never meaningful in a table."""
    topics = build_topics({0: 4})
    topics.set_data(representations={"Main": {0: Keywords(data=[("cat", 0.8)])}})
    topics.set_data(representations={"KeyBERT": {0: Keywords(data=[("feline", 0.7), ("pet", 0.5)])}})

    info = topics[0].to_info_dict()

    assert info["KeyBERT"] == ["feline", "pet"]


def test_media_is_shown_as_its_items():
    """One column holds the media itself, whichever aspect it came from and whatever its modality."""
    topics = build_topics({0: 4, 1: 4})
    media = Media(items={Modality.IMAGE: ["a.png"], Modality.AUDIO: ["b.wav"]}, captions=["a cat"])
    topics.set_data(representations={"Pictures": {0: media}})

    info = topics[0].to_info_dict()

    assert info["Representative_Items"] == ["a.png", "b.wav"]
    assert "Pictures" not in info
    assert "Representative_Items" not in topics[1].to_info_dict()


def test_a_column_does_not_depend_on_which_topic_comes_first():
    """Only the second topic has the aspect, which used to drop the column for every topic."""
    topics = build_topics({0: 4, 1: 4})
    topics.set_data(representations={"KeyBERT": {1: Keywords(data=[("feline", 0.7)])}})

    assert list(topics.to_dataframe()["KeyBERT"]) == [None, ["feline"]]


def test_name_carries_the_topic_id():
    """What tells two topics with similar keywords apart, and what 0.17's `Name` had."""
    topics = build_topics({0: 4})
    topics.set_data(representations={"Main": {0: Keywords(data=[("cat", 0.9), ("dog", 0.8)])}})

    assert topics[0].name == "0_cat_dog"
    assert topics[0].to_info_dict()["Name"] == "0_cat_dog"


def keyword_topics() -> Topics:
    """The outlier and two topics, each named by its keywords."""
    topics = build_topics({-1: 2, 0: 4, 1: 3})
    keywords = {
        -1: Keywords(data=[("the", 0.1), ("of", 0.1)]),
        0: Keywords(data=[("cat", 0.9), ("dog", 0.8)]),
        1: Keywords(data=[("car", 0.9), ("bike", 0.8)]),
    }
    topics.set_data(representations={"Main": keywords})
    return topics


def test_a_custom_label_leaves_the_names_alone():
    """Custom labels hold the labels set, and every other topic's name, by topic ID; names stay unchanged."""
    topics = keyword_topics()
    assert topics.custom_labels is None

    topics[0].custom_label = "Pets"

    assert topics.custom_labels == {-1: "-1_the_of", 0: "Pets", 1: "1_car_bike"}
    assert topics.names == {-1: "-1_the_of", 0: "0_cat_dog", 1: "1_car_bike"}


def test_a_zeroshot_label_is_never_prefixed():
    """A zero-shot topic is named after its zero-shot label, which is not a custom label."""
    topics = Topics().initialize([0] * 4, zeroshot_labels=["Politics"])

    assert topics[0].name == "Politics"
    assert topics.custom_labels is None


def test_a_custom_label_leaves_a_zeroshot_label_alone():
    """Labelling a zero-shot topic leaves its zero-shot label as its name."""
    topics = Topics().initialize([0] * 4, zeroshot_labels=["Politics"])
    topics[0].custom_label = "Elections"

    assert topics[0].name == "Politics"
    assert topics.custom_labels == {0: "Elections"}


def test_custom_name_is_a_column_once_a_topic_is_labelled():
    """`get_topic_info` shows `CustomName` beside `Name` once a topic has a custom label."""
    topics = keyword_topics()
    assert "CustomName" not in topics.to_dataframe().columns

    topics[0].custom_label = "Pets"
    info = topics.to_dataframe()

    assert list(info.columns[:4]) == ["Topic", "Count", "Name", "CustomName"]
    assert list(info["CustomName"]) == ["-1_the_of", "Pets", "1_car_bike"]


def test_label_stays_unprefixed():
    """`TopicHierarchy` names its nodes from `label`, which 0.17 left unprefixed."""
    topics = build_topics({0: 4})
    topics.set_data(representations={"Main": {0: Keywords(data=[("cat", 0.9), ("dog", 0.8)])}})

    assert topics[0].label == "cat_dog"


def test_representative_documents_are_not_truncated():
    """`get_topic_info` is a data accessor; the display layer already elides long text."""
    topics = build_topics({0: 4})
    long_document = "word " * 200
    topics.set_data(representative_documents={0: [long_document]})

    assert topics[0].to_info_dict()["Representative_Docs"] == [long_document]


def test_contains_checks_integer_topic_ids():
    """Membership checks match integer topic IDs and reject booleans and non-integers."""
    topics = build_topics({-1: 2, 0: 3, 1: 4, 3: 1})

    for present in (-1, 0, 1, 3, np.int64(-1), np.int64(3)):
        assert present in topics
    for absent in (2, 99, True, False, np.bool_(True), 0.0, "0", topics[0], [0]):
        assert absent not in topics
