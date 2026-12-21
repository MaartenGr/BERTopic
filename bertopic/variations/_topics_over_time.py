"""Topics over time (dynamic topic modeling) variation for BERTopic.
See: https://maartengr.github.io/BERTopic/getting_started/topicsovertime/topicsovertime.html.
"""

import numpy as np
import narwhals.stable.v2 as nw
from narwhals.stable.v2.typing import IntoDataFrame

from bertopic._config import get_output

from typing import TYPE_CHECKING
from sklearn.preprocessing import normalize
from tqdm import tqdm

from bertopic._utils import check_documents_type, check_is_fitted, check_vectorizer_is_fitted, MyLogger
from bertopic._corpus import Corpus
from bertopic._topics import Topics

if TYPE_CHECKING:
    from bertopic import BERTopic

logger = MyLogger()
logger.configure("WARNING")


def topics_over_time(
    topic_model: "BERTopic",
    docs: list[str],
    timestamps: list[str] | list[int],
    topics: list[int] | None = None,
    nr_bins: int | None = None,
    datetime_format: str | None = None,
    evolution_tuning: bool = True,
    global_tuning: bool = True,
    use_representation_model: bool = False,
) -> IntoDataFrame:
    """Create topics over time.

    To create the topics over time, BERTopic needs to be already fitted once.
    From the fitted models, the c-TF-IDF representations are calculate at
    each timestamp t. Then, the c-TF-IDF representations at timestamp t are
    averaged with the global c-TF-IDF representations in order to fine-tune the
    local representations.

    Note:
        Make sure to use a limited number of unique timestamps (<100) as the
        c-TF-IDF representation will be calculated at each single unique timestamp.
        Having a large number of unique timestamps can take some time to be calculated.
        Moreover, there aren't many use-cases where you would like to see the difference
        in topic representations over more than 100 different timestamps.

    Arguments:
        topic_model: The BERTopic instance
        docs: The documents you used when calling either `fit` or `fit_transform`
        timestamps: The timestamp of each document. This can be either a list of strings or ints.
                    If it is a list of ints, then the documents will be ordered in ascending order.
        topics: A list of topics where each topic is related to a document in `docs` and
                a timestamp in `timestamps`. You can use this to apply topics_over_time on
                a subset of the data. Make sure that `docs`, `timestamps`, and `topics`
                all correspond to one another and have the same size.
        nr_bins: The number of bins you want to create for the timestamps. The left interval will
                    be chosen as the timestamp. An additional column will be created with the
                    entire interval.
        datetime_format: The datetime format of `timestamps` if they are strings, eg "%d/%m/%Y".
                    Leave this at None for ISO 8601 timestamps, such as "2024-01-15".
        evolution_tuning: Fine-tune each topic representation at timestamp *t* by averaging its
                            c-TF-IDF matrix with the c-TF-IDF matrix at timestamp *t-1*. This creates
                            evolutionary topic representations.
        global_tuning: Fine-tune each topic representation at timestamp *t* by averaging its c-TF-IDF matrix
                    with the global c-TF-IDF matrix. Turn this off if you want to prevent words in
                    topic representations that could not be found in the documents at timestamp *t*.
        use_representation_model: Whether to use the representation model to extract topic words at each
                                  timestamp. This can yield better topic representations, but the model then
                                  runs for every topic at every timestamp, which is slow and, with an LLM,
                                  costly.

    Returns:
        topics_over_time: A polars DataFrame with columns:
            - Topic: The topic ID
            - Words: The top words for the topic at this timestamp
            - Frequency: The number of documents for the topic at this timestamp
            - Timestamp: The timestamp

    Examples:
    The timestamps variable represents the timestamp of each document. If you have over
    100 unique timestamps, it is advised to bin the timestamps as shown below:

    ```python
    from bertopic import BERTopic
    topic_model = BERTopic()
    topics, probs = topic_model.fit_transform(docs)
    topics_over_time = topic_model.topics_over_time(docs, timestamps, nr_bins=20)
    ```
    """
    check_documents_type(docs)
    check_is_fitted(topic_model)
    check_vectorizer_is_fitted(topic_model)

    # Parse timestamp strings here, since numpy's datetime64 only accepts ISO 8601
    if len(timestamps) > 0 and isinstance(timestamps[0], str):
        parsed = nw.from_dict({"timestamp": timestamps}, backend=get_output())
        timestamps = parsed["timestamp"].str.to_datetime(format=datetime_format).to_numpy()

    corpus = Corpus(
        documents=docs, topics=topics if topics else topic_model._topics.predictions, timestamps=timestamps
    )
    selected_topics = topics if topics else topic_model._topics.predictions
    global_c_tf_idf = normalize(topic_model.c_tf_idf_, axis=1, norm="l1", copy=False)
    global_rows = {topic_id: index for index, topic_id in enumerate(topic_model._topics.topic_ids())}
    corpus.timestamps = bin_timestamps(corpus, nr_bins=nr_bins) if nr_bins else corpus.timestamps
    corpus = corpus.sort_by_timestamps()

    if len(set(corpus.timestamps)) > 100:
        logger.warning(
            f"There are more than 100 unique timestamps (i.e., {len(set(corpus.timestamps))}) "
            "which significantly slows down the application. Consider setting `nr_bins` "
            "to a value lower than 100 to speed up calculation. "
        )

    topics_dict: dict = {}
    for index, timestamp in tqdm(enumerate(np.unique(corpus.timestamps)), disable=not topic_model.verbose):
        timestamp_indices = np.where(corpus.timestamps == timestamp)[0]
        selected_corpus = corpus.get_corpus_by_indices(indices=timestamp_indices)
        documents_per_topic = selected_corpus.group_documents_by_topic()
        c_tf_idf, words = topic_model._c_tf_idf(documents_per_topic, fit=False)
        if global_tuning or evolution_tuning:
            c_tf_idf = normalize(c_tf_idf, axis=1, norm="l1", copy=False)

        # Fine-tune the c-TF-IDF matrix at timestamp t by averaging it with the c-TF-IDF
        # matrix at timestamp t-1
        if evolution_tuning and index != 0:
            current_topics = sorted(list(documents_per_topic.keys()))
            overlapping_topics = sorted(
                list(set(previous_topics).intersection(set(current_topics)))  # noqa: F821
            )

            current_overlap_idx = [current_topics.index(topic) for topic in overlapping_topics]
            previous_overlap_idx = [
                previous_topics.index(topic)  # noqa: F821
                for topic in overlapping_topics
            ]

            c_tf_idf = c_tf_idf.tolil()
            c_tf_idf[current_overlap_idx] = (
                c_tf_idf[current_overlap_idx] + previous_c_tf_idf[previous_overlap_idx]  # noqa: F821
            ) / 2.0
            c_tf_idf = c_tf_idf.tocsr()

        # Fine-tune the timestamp c-TF-IDF representation based on the global c-TF-IDF representation
        # by simply taking the average of the two
        if global_tuning:
            selected_topics = [global_rows[topic_id] for topic_id in documents_per_topic.keys()]
            c_tf_idf = (global_c_tf_idf[selected_topics] + c_tf_idf) / 2.0

        if evolution_tuning:
            previous_topics = sorted(list(documents_per_topic.keys()))  # noqa: F841
            previous_c_tf_idf = c_tf_idf.copy()  # noqa: F841

        # Extract the words per topic
        topic_representations = topic_model._extract_words_per_topic(
            words, selected_corpus, c_tf_idf, calculate_aspects=False, fine_tune=use_representation_model
        )
        new_topics = Topics().initialize(selected_corpus.topics)
        new_topics.set_data(representations={"Main": topic_representations})
        topics_dict[timestamp] = new_topics

    return _topics_over_time_to_dataframe(topics_dict)


def _topics_over_time_to_dataframe(topics_dict: dict) -> IntoDataFrame:
    """Convert topics over time dictionary to a polars DataFrame.

    Arguments:
        topics_dict: Dictionary mapping timestamps to Topics objects.

    Returns:
        DataFrame with columns: Topic, Words, Frequency, Timestamp
    """
    topic_ids, words_list, frequencies, timestamps = [], [], [], []

    for timestamp, topics in topics_dict.items():
        for topic in topics:
            words_str = ", ".join(topic.representations["Main"].words[:5])
            topic_ids.append(topic.id)
            words_list.append(words_str)
            frequencies.append(topic.nr_documents)
            timestamps.append(timestamp)

    # A numpy array keeps dates as dates and numbers as numbers in either backend
    df = nw.from_dict(
        {
            "Topic": topic_ids,
            "Words": words_list,
            "Frequency": frequencies,
            "Timestamp": np.array(timestamps),
        },
        backend=get_output(),
    ).sort(["Timestamp", "Frequency"], descending=[False, True])
    return df.to_native()


def bin_timestamps(corpus: Corpus, nr_bins: int) -> np.ndarray:
    """Bins timestamps into specified number of bins and returns the start of each timestamp's bin.

    Args:
        corpus: The Corpus object containing timestamps.
        nr_bins: The number of bins to create.
    """
    # Dates are binned on their nanoseconds, and numbers as they are
    timestamps = corpus.timestamps
    if np.issubdtype(timestamps.dtype, np.datetime64):
        timestamps = timestamps.view(np.int64)

    # Create bin edges of the same type
    bin_edges = np.linspace(timestamps.min(), timestamps.max(), nr_bins + 1).astype(timestamps.dtype)

    # Assign each timestamp to a bin (returns bin indices) and last bin should include the max value
    bin_indices = np.digitize(timestamps, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, nr_bins - 1)

    return bin_edges[bin_indices].astype(corpus.timestamps.dtype)
