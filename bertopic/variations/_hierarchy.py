"""Hierarchical topic variation for BERTopic.
See: https://maartengr.github.io/BERTopic/getting_started/hierarchicaltopics/hierarchicaltopics.html.
"""

import numpy as np

from tqdm import tqdm
from scipy.sparse import csr_matrix
from scipy.cluster import hierarchy as sch
from typing import Callable, TYPE_CHECKING
from sklearn.metrics.pairwise import cosine_similarity

# BERTopic
from bertopic._utils import (
    check_documents_type,
    check_vectorizer_is_fitted,
    validate_distance_matrix,
    select_topic_representation,
    get_unique_distances,
)
from bertopic._topics import TopicHierarchy, Topic, Keywords
from bertopic._corpus import Corpus

if TYPE_CHECKING:
    from bertopic import BERTopic


def hierarchical_topics(
    topic_model: "BERTopic",
    docs: list[str],
    use_ctfidf: bool = True,
    linkage_function: Callable[[csr_matrix], np.ndarray] | None = None,
    distance_function: Callable[[csr_matrix], csr_matrix] | None = None,
    use_representation_model: bool | str = False,
) -> TopicHierarchy:
    """Create a hierarchy of topics.

    To create this hierarchy, BERTopic needs to be already fitted once.
    Then, a hierarchy is calculated on the distance matrix of the c-TF-IDF or topic embeddings
    representation using `scipy.cluster.hierarchy.linkage`.

    Based on that hierarchy, we calculate the topic representation at each
    merged step. This is a local representation, as we only assume that the
    chosen step is merged and not all others which typically improves the
    topic representation.

    Arguments:
        topic_model: The BERTopic instance
        docs: The documents you used when calling either `fit` or `fit_transform`
        use_ctfidf: Whether to calculate distances between topics based on c-TF-IDF embeddings. If False, the
                    embeddings from the embedding model are used.
        linkage_function: The linkage function to use. Default is:
                            `lambda x: sch.linkage(x, 'ward', optimal_ordering=True)`
        distance_function: The distance function to use on the c-TF-IDF matrix. Default is:
                            `lambda x: 1 - cosine_similarity(x)`.
                            You can pass any function that returns either a square matrix of
                            shape (n_samples, n_samples) with zeros on the diagonal and
                            non-negative values or condensed distance matrix of shape
                            (n_samples * (n_samples - 1) / 2,) containing the upper
                            triangular of the distance matrix.
        use_representation_model: Whether to use the representation model to extract topic words.
                                  This will make the process slower but can yield better topic representations.
                                  If a string is provided, the representation model with that name will be used.

    Returns:
        hierarchical_topics: A dataframe with one row for each merge of two topics, holding the merged
                             topic, its two children and the distance at which they were merged.

    Examples:
    ```python
    from bertopic import BERTopic
    topic_model = BERTopic()
    topics, probs = topic_model.fit_transform(docs)
    hierarchical_topics = topic_model.hierarchical_topics(docs)

    # Print the hierarchy as a tree
    print(topic_model.get_topic_tree(hierarchical_topics))
    ```

    A custom linkage function can be used as follows:

    ```python
    from scipy.cluster import hierarchy as sch
    from bertopic import BERTopic
    topic_model = BERTopic()
    topics, probs = topic_model.fit_transform(docs)

    # Hierarchical topics
    linkage_function = lambda x: sch.linkage(x, 'ward', optimal_ordering=True)
    hierarchical_topics = topic_model.hierarchical_topics(docs, linkage_function=linkage_function)
    ```
    """
    check_documents_type(docs)
    check_vectorizer_is_fitted(topic_model)
    if distance_function is None:
        distance_function = lambda x: 1 - cosine_similarity(x)

    if linkage_function is None:
        linkage_function = lambda x: sch.linkage(x, "ward", optimal_ordering=True)

    # Determine representation model parameters
    if isinstance(use_representation_model, str):
        aspect_to_return, fine_tune, calculate_aspects = use_representation_model, False, True
    elif use_representation_model is True:
        aspect_to_return, fine_tune, calculate_aspects = None, True, False
    else:
        aspect_to_return, fine_tune, calculate_aspects = None, False, False

    # Calculate distance matrix and linkage matrix (excluding outlier topic)
    embeddings = select_topic_representation(
        topic_model.c_tf_idf_, topic_model.topic_embeddings_, use_ctfidf
    )[0][topic_model._outliers :]
    X = distance_function(embeddings)
    X = validate_distance_matrix(X, embeddings.shape[0])
    Z = linkage_function(X)

    # Ensure distances are unique for correct fcluster behavior
    if len(Z[:, 2]) != len(np.unique(Z[:, 2])):
        Z[:, 2] = get_unique_distances(Z[:, 2])

    # Leaves keep their topic IDs, and merged topics are numbered after the largest one. Without gaps in
    # the topic IDs, these are the IDs that scipy gives the rows and merges of the linkage matrix
    leaf_topic_ids = topic_model._topics.topic_ids(outliers=False)
    n_leaves = len(leaf_topic_ids)
    first_merged_id = max(leaf_topic_ids) + 1
    node_ids = leaf_topic_ids + list(range(first_merged_id, first_merged_id + len(Z)))

    # Bag-of-words of each leaf topic
    documents_per_topic = Corpus(
        documents=docs, topics=np.array(topic_model.topics_)
    ).group_documents_by_topic()
    clean_documents = topic_model._preprocess_text([documents_per_topic[tid] for tid in leaf_topic_ids])
    words = topic_model.vectorizer_model.get_feature_names_out()
    bow = topic_model.vectorizer_model.transform(clean_documents)
    bows = {topic_id: bow[[index]] for index, topic_id in enumerate(leaf_topic_ids)}

    # Initialize hierarchy with leaf topics
    hierarchy = TopicHierarchy(linkage_matrix=Z, n_leaves=n_leaves)
    for topic_id in leaf_topic_ids:
        topic = topic_model._topics[topic_id]
        hierarchy.nodes[topic_id] = Topic(
            id=topic_id,
            representations={"Main": Keywords(data=topic_model.get_topic(topic_id))},
            c_tf_idf=topic.c_tf_idf,
            embedding=topic.embedding,
            nr_documents=topic.nr_documents,
            leaf_topic_ids=[topic_id],
        )

    # Build merged topics from linkage matrix
    for index in tqdm(range(len(Z)), disable=not topic_model.verbose):
        left_child_id = node_ids[int(Z[index][0])]
        right_child_id = node_ids[int(Z[index][1])]
        merge_distance = Z[index][2]
        new_id = node_ids[n_leaves + index]

        # Get child topics and merged topic
        left_child = hierarchy.nodes[left_child_id]
        right_child = hierarchy.nodes[right_child_id]
        merged_leaf_ids = left_child.leaf_topic_ids + right_child.leaf_topic_ids

        # Compute c-TF-IDF for merged topic from the bag-of-words of its two children
        bows[new_id] = bows.pop(left_child_id) + bows.pop(right_child_id)
        c_tf_idf = topic_model.ctfidf_model.transform(bows[new_id])

        # Select documents belonging to any of the merged leaf topics
        merged_leaf_set = set(merged_leaf_ids)
        topics_array = np.array(topic_model.topics_)
        doc_indices = np.where(np.isin(topics_array, list(merged_leaf_set)))[0]
        merged_docs = [docs[index] for index in doc_indices]

        # Create corpus with merged documents (all assigned to topic 0)
        merged_corpus = Corpus(documents=merged_docs, topics=np.zeros(len(merged_docs), dtype=int))
        words_per_topic = topic_model._extract_words_per_topic(
            words=words,
            corpus=merged_corpus,
            c_tf_idf=c_tf_idf,
            fine_tune=fine_tune,
            calculate_aspects=calculate_aspects,
            aspect_to_return=aspect_to_return,
        )

        # Compute weighted average embedding
        total_docs = left_child.nr_documents + right_child.nr_documents
        embedding = (
            left_child.embedding * left_child.nr_documents + right_child.embedding * right_child.nr_documents
        ) / total_docs

        # Create merged topic
        hierarchy.nodes[new_id] = Topic(
            id=new_id,
            representations={"Main": words_per_topic.get(0, Keywords())},
            c_tf_idf=c_tf_idf,
            embedding=embedding,
            nr_documents=total_docs,
            parent_id=None,  # Will be set if this gets merged later
            child_ids=(left_child_id, right_child_id),
            merge_distance=merge_distance,
            leaf_topic_ids=merged_leaf_ids,
        )

        # Set parent_id on children
        left_child.parent_id = new_id
        right_child.parent_id = new_id

    return hierarchy
