"""Topics per class variation for BERTopic.
See: https://maartengr.github.io/BERTopic/getting_started/topicsperclass/topicsperclass.html.
"""

import numpy as np
import narwhals.stable.v2 as nw
from narwhals.stable.v2.typing import IntoDataFrame

from bertopic._config import get_output

from typing import TYPE_CHECKING
from sklearn.preprocessing import normalize
from tqdm import tqdm

from bertopic._utils import check_documents_type, check_vectorizer_is_fitted, MyLogger
from bertopic._corpus import Corpus
from bertopic._topics import Topics

if TYPE_CHECKING:
    from bertopic import BERTopic

logger = MyLogger()
logger.configure("WARNING")


def topics_per_class(
    topic_model: "BERTopic",
    docs: list[str],
    classes: list[int | str],
    global_tuning: bool = True,
    use_representation_model: bool = False,
) -> IntoDataFrame:
    """Create topics per class.

    To create the topics per class, BERTopic needs to be already fitted once.
    From the fitted models, the c-TF-IDF representations are calculated at
    each class c. Then, the c-TF-IDF representations at class c are
    averaged with the global c-TF-IDF representations in order to fine-tune the
    local representations. This can be turned off if the pure representation is
    needed.

    Note:
        Make sure to use a limited number of unique classes (<100) as the
        c-TF-IDF representation will be calculated at each single unique class.
        Having a large number of unique classes can take some time to be calculated.

    Arguments:
        topic_model: The BERTopic instance
        docs: The documents you used when calling either `fit` or `fit_transform`
        classes: The class of each document. This can be either a list of strings or ints.
        global_tuning: Fine-tune each topic representation for class c by averaging its c-TF-IDF matrix
                       with the global c-TF-IDF matrix. Turn this off if you want to prevent words in
                       topic representations that could not be found in the documents for class c.
        use_representation_model: Whether to use the representation model to extract topic words for each
                                  class. This can yield better topic representations, but the model then
                                  runs for every topic in every class, which is slow and, with an LLM,
                                  costly.

    Returns:
        topics_per_class: A polars DataFrame with columns:
            - Topic: The topic ID
            - Words: The top words for the topic in this class
            - Frequency: The number of documents for the topic in this class
            - Class: The class label

    Examples:
    ```python
    from bertopic import BERTopic
    topic_model = BERTopic()
    topics, probs = topic_model.fit_transform(docs)
    topics_per_class = topic_model.topics_per_class(docs, classes)
    ```
    """
    check_documents_type(docs)
    check_vectorizer_is_fitted(topic_model)
    corpus = Corpus(documents=docs, topics=topic_model._topics.predictions, classes=classes)
    global_c_tf_idf = normalize(topic_model.c_tf_idf_, axis=1, norm="l1", copy=False)
    global_rows = {topic_id: index for index, topic_id in enumerate(topic_model._topics.topic_ids())}

    # For each unique class, create topic representations
    topics_dict: dict[str | int, Topics] = {}
    for _, class_ in tqdm(enumerate(set(classes)), disable=not topic_model.verbose):
        # Calculate c-TF-IDF representation for a specific class
        class_indices = np.where(corpus.classes == class_)[0]
        selected_corpus = corpus.get_corpus_by_indices(indices=class_indices)
        documents_per_topic = selected_corpus.group_documents_by_topic()
        c_tf_idf, words = topic_model._c_tf_idf(documents_per_topic, fit=False)

        # Fine-tune the class c-TF-IDF representation based on the global c-TF-IDF representation
        # by simply taking the average of the two
        if global_tuning:
            topic_indices = [global_rows[topic_id] for topic_id in documents_per_topic]
            c_tf_idf = normalize(c_tf_idf, axis=1, norm="l1", copy=False)
            c_tf_idf = (global_c_tf_idf[topic_indices] + c_tf_idf) / 2.0

        # Extract the words per topic
        topic_representations = topic_model._extract_words_per_topic(
            words, selected_corpus, c_tf_idf, calculate_aspects=False, fine_tune=use_representation_model
        )
        new_topics = Topics().initialize(selected_corpus.topics)
        new_topics.set_data(representations={"Main": topic_representations})
        topics_dict[class_] = new_topics

    return _topics_per_class_to_dataframe(topics_dict)


def _topics_per_class_to_dataframe(topics_dict: dict[str | int, Topics]) -> IntoDataFrame:
    """Convert topics per class dictionary to a polars DataFrame.

    Arguments:
        topics_dict: Dictionary mapping class labels to Topics objects.

    Returns:
        DataFrame with columns: Topic, Words, Frequency, Class
    """
    rows = []
    for class_, topics in topics_dict.items():
        for topic in topics:
            words_str = ", ".join(topic.representations["Main"].words[:5])
            rows.append(
                {
                    "Topic": topic.id,
                    "Words": words_str,
                    "Frequency": topic.nr_documents,
                    "Class": class_,
                }
            )

    data = {column: [row.get(column) for row in rows] for column in rows[0]}
    df = nw.from_dict(data, backend=get_output())
    return df.sort(["Class", "Frequency"], descending=[False, True]).to_native()
