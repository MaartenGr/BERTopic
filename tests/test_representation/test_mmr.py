import numpy as np

from bertopic.representation._mmr import mmr


def test_mmr_top_n_larger_than_candidate_words():
    # A topic with fewer candidate words than top_n (the default is 10)
    # used to crash with ValueError from np.argmax on an empty array.
    doc_embedding = np.array([[1.0, 0.0]])
    word_embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])

    selected = mmr(doc_embedding, word_embeddings, ["a", "b", "c"], top_n=10)

    assert sorted(selected) == ["a", "b", "c"]
    assert selected[0] == "a"


def test_mmr_no_candidates():
    assert mmr(np.array([[1.0, 0.0]]), np.empty((0, 2)), [], top_n=10) == []
