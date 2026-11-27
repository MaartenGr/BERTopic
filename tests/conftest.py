import copy
import gc
import importlib
import importlib.util
import sys
import types

import pytest
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from bertopic.vectorizers import OnlineCountVectorizer
from bertopic.representation import BaseRepresentation, KeyBERTInspired, MaximalMarginalRelevance
from bertopic._topics import Label
from bertopic.dimensionality import BaseDimensionalityReduction
from sklearn.linear_model import LogisticRegression


def cuml_available():
    """Check whether cuML is installed, since the GPU fixtures require CUDA."""
    try:
        return importlib.util.find_spec("cuml") is not None
    except ImportError:
        return False


@pytest.fixture(autouse=True, scope="module")
def collect_garbage():
    """Free what a test file leaves behind, since a copied embedding model is only freed by a full collection."""
    yield
    gc.collect()


# Every fitted model fixture, for tests that must hold across all pipeline variants
ALL_MODEL_FIXTURES = [
    "base_topic_model",
    "kmeans_pca_topic_model",
    "custom_topic_model",
    "merged_topic_model",
    "reduced_topic_model",
    "online_topic_model",
    "supervised_topic_model",
    "representation_topic_model",
    "zeroshot_topic_model",
    pytest.param(
        "cuml_base_topic_model",
        marks=pytest.mark.skipif(not cuml_available(), reason="cuML not available"),
    ),
]


class UppercaseLabel(BaseRepresentation):
    """Labels each topic with its top two keywords in uppercase, and records the keywords it was handed."""

    def __init__(self):
        self.calls = []

    def extract_topics(self, topic_model, corpus, topic_representations, c_tf_idf):
        self.calls.append(topic_representations)
        return {
            topic: Label(" ".join(keywords.words[:2]).upper())
            for topic, keywords in topic_representations.items()
        }


@pytest.fixture
def uppercase_label():
    """A representation model whose output is easy to recognize, so a test can tell whether it ran."""
    return UppercaseLabel()


@pytest.fixture
def stand_in_clients(monkeypatch):
    """Import a module against stand-ins for the LLM client libraries, which CI never installs."""
    libraries = {
        "openai": {
            "OpenAI": object,
            "RateLimitError": type("RateLimitError", (Exception,), {}),
            "BadRequestError": type("BadRequestError", (Exception,), {"code": None}),
        },
        "ollama": {"chat": None},
        "litellm": {"completion": None, "RateLimitError": type("RateLimitError", (Exception,), {})},
        "llama_cpp": {"Llama": type("Llama", (), {})},
    }
    for name, attributes in libraries.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attributes))

    def load(module):
        # Recorded before it is dropped, so the module bound to the stand-ins goes again after the test
        monkeypatch.setitem(sys.modules, module, None)
        del sys.modules[module]
        return importlib.import_module(module)

    return load


@pytest.fixture(scope="session")
def embedding_model():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model


@pytest.fixture(scope="session")
def document_embeddings(documents, embedding_model):
    embeddings = embedding_model.encode(documents)
    return embeddings


@pytest.fixture(scope="session")
def reduced_embeddings(document_embeddings):
    reduced_embeddings = UMAP(n_neighbors=10, n_components=2, min_dist=0.0, metric="cosine").fit_transform(
        document_embeddings
    )
    return reduced_embeddings


@pytest.fixture(scope="session")
def documents():
    newsgroup_docs = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))["data"][:1000]
    return newsgroup_docs


@pytest.fixture(scope="session")
def targets():
    data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    y = data["target"][:1000]
    return y


@pytest.fixture(scope="session")
def classes(targets):
    """Human-readable class name per document, aligned with the `documents` fixture."""
    data = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"))
    return [data["target_names"][target] for target in targets]


@pytest.fixture(scope="session")
def base_topic_model(documents, document_embeddings, embedding_model):
    model = BERTopic(embedding_model=embedding_model, calculate_probabilities=True)
    model.umap_model.random_state = 42
    model.hdbscan_model.min_cluster_size = 3
    model.fit(documents, document_embeddings)
    return model


@pytest.fixture(scope="session")
def gap_topic_models(base_topic_model, documents, document_embeddings):
    """The base model with topic 1 merged into topic 0, so that its topic IDs skip 1, and the same topics
    numbered without the gap, where topic 2 is topic 1, topic 3 is topic 2, and so on.
    """
    gap = copy.deepcopy(base_topic_model)
    topics = [0 if topic == 1 else topic for topic in gap.topics_]
    gap.update_topics(documents, topics=topics, embeddings=document_embeddings)

    no_gap = copy.deepcopy(gap)
    topics = [topic - 1 if topic > 1 else topic for topic in gap.topics_]
    no_gap.update_topics(documents, topics=topics, embeddings=document_embeddings)
    return gap, no_gap


@pytest.fixture(scope="session")
def zeroshot_topic_model(documents, document_embeddings, embedding_model):
    zeroshot_topic_list = ["religion", "cars", "electronics"]
    model = BERTopic(
        embedding_model=embedding_model,
        calculate_probabilities=True,
        zeroshot_topic_list=zeroshot_topic_list,
        zeroshot_min_similarity=0.3,
    )
    model.umap_model.random_state = 42
    model.hdbscan_model.min_cluster_size = 2
    model.fit(documents, document_embeddings)
    return model


@pytest.fixture(scope="session")
def custom_topic_model(documents, document_embeddings, embedding_model):
    umap_model = UMAP(n_neighbors=15, n_components=6, min_dist=0.0, metric="cosine", random_state=42)
    hdbscan_model = HDBSCAN(
        min_cluster_size=3,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        embedding_model=embedding_model,
        calculate_probabilities=True,
    ).fit(documents, document_embeddings)
    return model


@pytest.fixture(scope="session")
def representation_topic_model(documents, document_embeddings, embedding_model):
    umap_model = UMAP(n_neighbors=15, n_components=6, min_dist=0.0, metric="cosine", random_state=42)
    hdbscan_model = HDBSCAN(
        min_cluster_size=3,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )
    representation_model = {
        "Main": KeyBERTInspired(),
        "MMR": [KeyBERTInspired(top_n_words=30), MaximalMarginalRelevance()],
    }
    model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        embedding_model=embedding_model,
        representation_model=representation_model,
        calculate_probabilities=True,
    ).fit(documents, document_embeddings)
    return model


@pytest.fixture(scope="session")
def reduced_topic_model(custom_topic_model, documents):
    model = copy.deepcopy(custom_topic_model)
    model.reduce_topics(documents, nr_topics="auto")
    return model


@pytest.fixture(scope="session")
def merged_topic_model(custom_topic_model, documents):
    model = copy.deepcopy(custom_topic_model)

    # Merge once
    topics_to_merge = [[1, 2], [3, 4]]
    model.merge_topics(documents, topics_to_merge)

    # Merge second time
    topics_to_merge = [[5, 6, 7]]
    model.merge_topics(documents, topics_to_merge)
    return model


@pytest.fixture(scope="session")
def kmeans_pca_topic_model(documents, document_embeddings, embedding_model):
    hdbscan_model = KMeans(n_clusters=15, random_state=42)
    dim_model = PCA(n_components=5)
    model = BERTopic(
        hdbscan_model=hdbscan_model,
        umap_model=dim_model,
        embedding_model=embedding_model,
    ).fit(documents, document_embeddings)
    return model


@pytest.fixture(scope="session")
def supervised_topic_model(documents, document_embeddings, embedding_model, targets):
    empty_dimensionality_model = BaseDimensionalityReduction()
    clf = LogisticRegression()

    model = BERTopic(
        embedding_model=embedding_model,
        umap_model=empty_dimensionality_model,
        hdbscan_model=clf,
    ).fit(documents, embeddings=document_embeddings, y=targets)
    return model


@pytest.fixture(scope="session")
def online_topic_model(documents, document_embeddings, embedding_model):
    umap_model = PCA(n_components=5)
    cluster_model = MiniBatchKMeans(n_clusters=50, random_state=0)
    vectorizer_model = OnlineCountVectorizer(stop_words="english", decay=0.01)
    model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=cluster_model,
        vectorizer_model=vectorizer_model,
        embedding_model=embedding_model,
    )

    for index in range(0, len(documents), 200):
        model.partial_fit(documents[index : index + 200], document_embeddings[index : index + 200])

    return model


@pytest.fixture(scope="session")
def cuml_base_topic_model(documents, document_embeddings, embedding_model):
    from cuml.cluster import HDBSCAN as cuml_hdbscan
    from cuml.manifold import UMAP as cuml_umap

    model = BERTopic(
        embedding_model=embedding_model,
        calculate_probabilities=True,
        umap_model=cuml_umap(n_components=5, n_neighbors=5, random_state=42),
        hdbscan_model=cuml_hdbscan(min_cluster_size=3, prediction_data=True),
    )
    model.fit(documents, document_embeddings)
    return model


@pytest.fixture(scope="session")
def image_paths(tmp_path_factory):
    """Write small solid-colour images to disk and return their file paths."""
    from PIL import Image

    directory = tmp_path_factory.mktemp("images")
    paths = []

    for index in range(30):
        # Cycle through red, green, and blue so the images form three clear groups
        color = [(200, 40, 40), (40, 200, 40), (40, 40, 200)][index % 3]
        path = directory / f"image_{index}.png"
        Image.new("RGB", (32, 32), color).save(path)
        paths.append(str(path))

    return paths
