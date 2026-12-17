import os
import json
import numpy as np

from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


# HuggingFace Hub
try:
    from huggingface_hub import (
        create_repo,
        get_hf_file_metadata,
        hf_hub_download,
        hf_hub_url,
        list_repo_files,
        repo_type_and_id_from_hf_id,
        upload_folder,
    )

    _has_hf_hub = True
except ImportError:
    _has_hf_hub = False

# Typing
from typing import Callable, Union

# Image check
try:
    from PIL import Image

    _has_vision = True
except ImportError:
    _has_vision = False

from sklearn.feature_extraction.text import CountVectorizer

from bertopic._corpus import Modality
from bertopic._topics import Topics

# Pytorch check
_has_torch = find_spec("torch") is not None


TOPICS_NAME = "topics.json"
CONFIG_NAME = "config.json"

# Summaries are files beside the model, one folder per modality. `images/` predates the
# others, which is why every save back to 0.17 still loads its collages.
SUMMARY_FOLDERS = {Modality.IMAGE: "images", Modality.VIDEO: "videos", Modality.AUDIO: "audio"}

HF_WEIGHTS_NAME = "topic_embeddings.bin"  # default pytorch pkl
HF_SAFE_WEIGHTS_NAME = "topic_embeddings.safetensors"  # safetensors version

CTFIDF_WEIGHTS_NAME = "ctfidf.bin"  # default pytorch pkl
CTFIDF_SAFE_WEIGHTS_NAME = "ctfidf.safetensors"  # safetensors version
CTFIDF_CFG_NAME = "ctfidf_config.json"

MODEL_CARD_TEMPLATE = """
---
tags:
- bertopic
library_name: bertopic
pipeline_tag: {PIPELINE_TAG}
---

# {MODEL_NAME}

This is a [BERTopic](https://github.com/MaartenGr/BERTopic) model.
BERTopic is a flexible and modular topic modeling framework that allows for the generation of easily interpretable topics from large datasets.

## Usage

To use this model, please install BERTopic:

```
pip install -U bertopic
```

You can use the model as follows:

```python
from bertopic import BERTopic
topic_model = BERTopic.load("{PATH}")

topic_model.get_topic_info()
```

## Topic overview

* Number of topics: {NR_TOPICS}
* Number of training documents: {NR_DOCUMENTS}

<details>
  <summary>Click here for an overview of all topics.</summary>

  {TOPICS}

</details>

## Training hyperparameters

{HYPERPARAMS}

## Framework versions

{FRAMEWORKS}
"""


def migrate_topics_pre_0_17_4(topics_dict: dict) -> Topics:
    """Migrate old format (<=0.17.4) topics dict to new format.

    Old format:
        {
            "topic_representations": {"-1": [["word", 0.5], ...], ...},
            "topics": [0, 1, -1, ...],
            "topic_sizes": {"-1": 100, ...},
            "topic_mapper": [[...], [...]],
            "topic_labels": {"-1": "...", ...},
            "custom_labels": null or [...],
            "_outliers": 1,
            "topic_aspects": {"Aspect": {"-1": [...], ...}, ...}
        }

    New format uses Topics.to_dict() structure.
    """
    from bertopic._topics import Topics, Topic, Keywords, TopicType

    # Get unique topic IDs from representations (more reliable than predictions)
    topic_ids = sorted([int(k) for k in topics_dict.get("topic_representations", {}).keys()])

    # Build Topics object
    topics = Topics()
    topics.predictions = list(topics_dict.get("topics", []))

    # Reconstruct mapping from topic_mapper (2D array of mappings history)
    topic_mapper = topics_dict.get("topic_mapper")
    if topic_mapper and len(topic_mapper) > 0:
        # The last row contains the most recent mapping
        # Format: each row is [original_id_0_maps_to, original_id_1_maps_to, ...]
        # Index corresponds to original ID (offset by outliers)
        has_outliers = topics_dict.get("_outliers", 0)
        last_mapping = topic_mapper[-1] if isinstance(topic_mapper[0], list) else topic_mapper

        mapping_dict = {}
        for idx, mapped_to in enumerate(last_mapping):
            original_id = idx - has_outliers
            mapping_dict[original_id] = int(mapped_to)

        topics.mapping._mapping = mapping_dict
        topics.mapping._recent_mapping = mapping_dict.copy()

    # Custom labels (if set, these override generated labels)
    custom_labels = topics_dict.get("custom_labels")
    custom_labels_dict = {}
    if custom_labels:
        for idx, label in enumerate(custom_labels):
            topic_id = idx - topics_dict.get("_outliers", 0)
            custom_labels_dict[topic_id] = label

    # Create Topic objects
    for topic_id in topic_ids:
        str_id = str(topic_id)
        topic_type = TopicType.OUTLIER if topic_id == -1 else TopicType.NORMAL
        nr_documents = topics_dict.get("topic_sizes", {}).get(str_id, 0)

        # Main representation in <= v0.17.4 is always "Keywords"
        rep_data = topics_dict.get("topic_representations", {}).get(str_id, [])
        representations = {"Main": Keywords(data=[tuple(item) for item in rep_data])}

        # Every label was saved, so one the keywords generate anyway stays derived, and only a
        # label they would not produce, a zero-shot label, is kept
        zeroshot_label = topics_dict.get("topic_labels", {}).get(str_id)
        if zeroshot_label == f"{topic_id}_" + "_".join(word for word, _ in rep_data[:4]):
            zeroshot_label = None

        # Topic aspects (additional representations)
        for aspect_name, aspect_data in topics_dict.get("topic_aspects", {}).items():
            if aspect_name == "Visual_Aspect":
                # 0.17.x wrote a `True` marker here; the images live beside the model as JPEGs
                continue

            aspect_value = aspect_data[str_id]
            representations[aspect_name] = Keywords(data=[tuple(item) for item in aspect_value])

        # Create Topic
        topic = Topic(
            id=topic_id,
            custom_label=custom_labels_dict.get(topic_id),
            zeroshot_label=zeroshot_label,
            nr_documents=nr_documents,
            topic_type=topic_type,
            representations=representations,
            representative_documents=[],
        )

        topics.topics[topic_id] = topic

    return topics


def push_to_hf_hub(
    model,
    repo_id: str,
    commit_message: str = "Add BERTopic model",
    token: str | None = None,
    revision: str | None = None,
    private: bool = False,
    create_pr: bool = False,
    model_card: bool = True,
    serialization: str = "safetensors",
    save_embedding_model: Union[str, bool] = True,
    save_ctfidf: bool = False,
):
    """Push your BERTopic model to a HuggingFace Hub.

    Arguments:
        model: The BERTopic model to push
        repo_id: The name of your HuggingFace repository
        commit_message: A commit message
        token: Token to add if not already logged in
        revision: Repository revision
        private: Whether to create a private repository
        create_pr: Whether to upload the model as a Pull Request
        model_card: Whether to automatically create a modelcard
        serialization: The type of serialization.
                       Either `safetensors` or `pytorch`
        save_embedding_model: A pointer towards a HuggingFace model to be loaded in with
                                SentenceTransformers. E.g.,
                                `google/embeddinggemma-2`
        save_ctfidf: Whether to save c-TF-IDF information
    """
    if not _has_hf_hub:
        raise ValueError(
            "Make sure you have the huggingface hub installed via `pip install --upgrade huggingface_hub`"
        )

    # Create repo if it doesn't exist yet and infer complete repo_id
    repo_url = create_repo(repo_id, token=token, private=private, exist_ok=True)
    _, repo_owner, repo_name = repo_type_and_id_from_hf_id(repo_url)
    repo_id = f"{repo_owner}/{repo_name}"

    # Temporarily save model and push to HF
    with TemporaryDirectory() as tmpdir:
        # Save model weights and config.
        model.save(
            tmpdir,
            serialization=serialization,
            save_embedding_model=save_embedding_model,
            save_ctfidf=save_ctfidf,
        )

        # Add README if it does not exist
        try:
            get_hf_file_metadata(hf_hub_url(repo_id=repo_id, filename="README.md", revision=revision))
        except:  # noqa: E722
            if model_card:
                readme_text = generate_readme(model, repo_id)
                readme_path = Path(tmpdir) / "README.md"
                readme_path.write_text(readme_text, encoding="utf8")

        # Upload model
        return upload_folder(
            repo_id=repo_id,
            folder_path=tmpdir,
            revision=revision,
            create_pr=create_pr,
            commit_message=commit_message,
        )


def load_local_files(path):
    """Load local BERTopic files."""
    # Load json configs
    topics = load_cfg_from_json(path / TOPICS_NAME)
    params = load_cfg_from_json(path / CONFIG_NAME)

    # Load Topic Embeddings
    safetensor_path = path / HF_SAFE_WEIGHTS_NAME
    if safetensor_path.is_file():
        tensors = load_safetensors(safetensor_path)
    else:
        torch_path = path / HF_WEIGHTS_NAME
        if torch_path.is_file():
            import torch

            tensors = torch.load(torch_path, map_location="cpu", weights_only=True)
            tensors = {k: v.numpy() for k, v in tensors.items()}

    # c-TF-IDF
    try:
        ctfidf_tensors = None
        safetensor_path = path / CTFIDF_SAFE_WEIGHTS_NAME
        if safetensor_path.is_file():
            ctfidf_tensors = load_safetensors(safetensor_path)
        else:
            torch_path = path / CTFIDF_WEIGHTS_NAME
            if torch_path.is_file():
                import torch

                ctfidf_tensors = torch.load(torch_path, map_location="cpu", weights_only=True)
                ctfidf_tensors = {k: v.numpy() for k, v in ctfidf_tensors.items()}
        ctfidf_config = load_cfg_from_json(path / CTFIDF_CFG_NAME)
    except:  # noqa: E722
        ctfidf_config, ctfidf_tensors = None, None

    # Load the summaries of every topic that has them, since a topic of text has none
    names = [file.relative_to(path).as_posix() for file in path.glob("*/*")]
    summaries = read_summaries(names, lambda name: path / name)

    return topics, params, tensors, ctfidf_tensors, ctfidf_config, summaries


def load_files_from_hf(path):
    """Load files from HuggingFace."""
    path = str(path)

    # Configs
    topics = load_cfg_from_json(hf_hub_download(path, TOPICS_NAME, revision=None))
    params = load_cfg_from_json(hf_hub_download(path, CONFIG_NAME, revision=None))

    # Topic Embeddings
    try:
        tensors = hf_hub_download(path, HF_SAFE_WEIGHTS_NAME, revision=None)
        tensors = load_safetensors(tensors)
    except:  # noqa: E722
        tensors = hf_hub_download(path, HF_WEIGHTS_NAME, revision=None)
        import torch

        tensors = torch.load(tensors, map_location="cpu", weights_only=True)

    # c-TF-IDF
    try:
        ctfidf_config = load_cfg_from_json(hf_hub_download(path, CTFIDF_CFG_NAME, revision=None))
        try:
            ctfidf_tensors = hf_hub_download(path, CTFIDF_SAFE_WEIGHTS_NAME, revision=None)
            ctfidf_tensors = load_safetensors(ctfidf_tensors)
        except:  # noqa: E722
            ctfidf_tensors = hf_hub_download(path, CTFIDF_WEIGHTS_NAME, revision=None)
            import torch

            ctfidf_tensors = torch.load(ctfidf_tensors, map_location="cpu", weights_only=True)
    except:  # noqa: E722
        ctfidf_config, ctfidf_tensors = None, None

    # Load the summaries of every topic that has them. Listing needs the Hub itself, so
    # offline the model still loads, only without them
    try:
        names = list_repo_files(path)
    except:  # noqa: E722
        names = []
    summaries = read_summaries(names, lambda name: hf_hub_download(path, name))

    return topics, params, tensors, ctfidf_tensors, ctfidf_config, summaries


def read_summaries(names: list[str], fetch: Callable[[str], Union[str, Path]]) -> dict[int, dict]:
    """Read the saved summaries among `names`, keyed by topic and then by modality.

    A picture opens as an image and a montage is read back as the WAV bytes it was saved
    as. `fetch` turns a name into a local file, which for a model on the Hub is a download.
    """
    modalities = {folder: modality for modality, folder in SUMMARY_FOLDERS.items()}
    summaries = defaultdict(dict)
    for name in names:
        folder, _, file = name.partition("/")
        modality, suffix = modalities.get(folder), Path(file).suffix

        # Only the pictures and montages BERTopic wrote count, not what an operating system
        # leaves in a folder, and pictures need Pillow, which is an extra
        if modality is None or suffix not in (".jpg", ".wav") or (suffix == ".jpg" and not _has_vision):
            continue

        local = Path(fetch(name))
        summary = local.read_bytes() if suffix == ".wav" else Image.open(local)
        summaries[int(local.stem)][modality] = summary
    return dict(summaries)


def generate_readme(model, repo_id: str):
    """Generate README for HuggingFace model card."""
    model_card = MODEL_CARD_TEMPLATE
    topic_table_head = "| Topic ID | Topic Keywords | Topic Frequency | Label | \n|----------|----------------|-----------------|-------| \n"

    # Get Statistics
    model_name = repo_id.split("/")[-1]
    params = {param: value for param, value in model.get_params().items() if "model" not in param}
    params = "\n".join([f"* {param}: {value}" for param, value in params.items()])
    topics = sorted(list(set(model.topics_)))
    nr_topics = str(len(set(model.topics_)))

    if model.topic_sizes_ is not None:
        nr_documents = str(sum(model.topic_sizes_.values()))
    else:
        nr_documents = ""

    # Topic information
    topic_keywords = [" - ".join(next(zip(*model.get_topic(topic)))[:5]) for topic in topics]
    topic_freq = [model.get_topic_freq(topic) for topic in topics]
    names = model.topic_labels_
    topic_labels = model.custom_labels_ or [names[topic] for topic in topics]
    topics = [
        f"| {topic} | {topic_keywords[index]} | {topic_freq[index]} | {topic_labels[index]} | \n"
        for index, topic in enumerate(topics)
    ]
    topics = topic_table_head + "".join(topics)
    frameworks = "\n".join([f"* {param}: {value}" for param, value in get_package_versions().items()])

    # Fill Statistics into model card
    model_card = model_card.replace("{MODEL_NAME}", model_name)
    model_card = model_card.replace("{PATH}", repo_id)
    model_card = model_card.replace("{NR_TOPICS}", nr_topics)
    model_card = model_card.replace("{TOPICS}", topics.strip())
    model_card = model_card.replace("{NR_DOCUMENTS}", nr_documents)
    model_card = model_card.replace("{HYPERPARAMS}", params)
    model_card = model_card.replace("{FRAMEWORKS}", frameworks)

    # Fill Pipeline tag
    has_visual_aspect = check_has_visual_aspect(model)
    if not has_visual_aspect:
        model_card = model_card.replace("{PIPELINE_TAG}", "text-classification")
    else:
        model_card = model_card.replace(
            "pipeline_tag: {PIPELINE_TAG}\n", ""
        )  # TODO add proper tag for this instance

    return model_card


def save_hf(model, save_directory, serialization: str):
    """Save topic embeddings, either safely (using safetensors) or using legacy pytorch."""
    tensors = np.array(model.topic_embeddings_, dtype=np.float32)

    if serialization == "safetensors":
        tensors = {"topic_embeddings": tensors}
        save_safetensors(save_directory / HF_SAFE_WEIGHTS_NAME, tensors)
    if serialization == "pytorch":
        assert _has_torch, "`pip install pytorch` to save as bin"
        import torch

        tensors = {"topic_embeddings": torch.from_numpy(tensors)}
        torch.save(tensors, save_directory / HF_WEIGHTS_NAME)


def save_ctfidf(model, save_directory: str, serialization: str):
    """Save c-TF-IDF sparse matrix."""
    indptr = model.c_tf_idf_.indptr
    indices = model.c_tf_idf_.indices
    data = model.c_tf_idf_.data
    shape = np.array(model.c_tf_idf_.shape)
    diag = np.array(model.ctfidf_model._idf_diag.data)

    if serialization == "safetensors":
        tensors = {
            "indptr": indptr,
            "indices": indices,
            "data": data,
            "shape": shape,
            "diag": diag,
        }
        save_safetensors(save_directory / CTFIDF_SAFE_WEIGHTS_NAME, tensors)
    if serialization == "pytorch":
        assert _has_torch, "`pip install pytorch` to save as .bin"
        import torch

        tensors = {
            "indptr": torch.from_numpy(indptr),
            "indices": torch.from_numpy(indices),
            "data": torch.from_numpy(data),
            "shape": torch.from_numpy(shape),
            "diag": torch.from_numpy(diag),
        }
        torch.save(tensors, save_directory / CTFIDF_WEIGHTS_NAME)


def save_ctfidf_config(model, path):
    """Save parameters to recreate CountVectorizer and c-TF-IDF."""
    config = {}

    # Recreate ClassTfidfTransformer
    config["ctfidf_model"] = {
        "bm25_weighting": model.ctfidf_model.bm25_weighting,
        "reduce_frequent_words": model.ctfidf_model.reduce_frequent_words,
    }

    # Recreate CountVectorizer, reading its parameters from any subclass, such as OnlineCountVectorizer
    cv_params = {name: getattr(model.vectorizer_model, name) for name in CountVectorizer().get_params()}
    del cv_params["tokenizer"], cv_params["preprocessor"], cv_params["dtype"]
    if not isinstance(cv_params["analyzer"], str):
        del cv_params["analyzer"]

    config["vectorizer_model"] = {
        "params": cv_params,
        "vocab": model.vectorizer_model.vocabulary_,
    }

    with path.open("w") as f:
        json.dump(config, f, indent=2, cls=NumpyEncoder)


def save_config(model, path: str, embedding_model):
    """Save BERTopic configuration."""
    path = Path(path)
    params = model.get_params()
    config = {param: value for param, value in params.items() if "model" not in param}

    # Embedding model tag to be used in sentence-transformers
    if isinstance(embedding_model, str):
        config["embedding_model"] = embedding_model

    with path.open("w") as f:
        json.dump(config, f, indent=2)

    return config


def check_has_visual_aspect(model):
    """Check if model has visual aspect by inspecting _topics directly."""
    if _has_vision:
        for topic in model._topics:
            if topic.media is not None and isinstance(topic.media.collage, Image.Image):
                return True
    return False


def save_summaries(model, directory: Path):
    """Save each topic's summaries beside the model, since JSON is no place for a picture or a sound."""
    for topic in model._topics:
        summaries = topic.media.summaries if topic.media is not None else {}
        for modality, summary in summaries.items():
            folder = directory / SUMMARY_FOLDERS[modality]
            folder.mkdir(exist_ok=True, parents=True)
            if isinstance(summary, bytes):
                (folder / f"{topic.id}.wav").write_bytes(summary)
            else:
                summary.save(folder / f"{topic.id}.jpg")


def save_topics(model, path: str):
    """Save Topic-specific information using new Topics format."""
    path = Path(path)
    topics_dict = model._topics.to_dict()

    # Mark visual aspects (images saved separately by save_summaries)
    if check_has_visual_aspect(model):
        topics_dict["has_visual_aspect"] = True

    with path.open("w") as f:
        json.dump(topics_dict, f, indent=2, cls=NumpyEncoder)


def load_cfg_from_json(json_file: Union[str, os.PathLike]):
    """Load configuration from json."""
    with open(json_file, "r", encoding="utf-8") as reader:
        text = reader.read()
    return json.loads(text)


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super(NumpyEncoder, self).default(obj)


def get_package_versions():
    """Get versions of main dependencies of BERTopic."""
    try:
        import platform
        from numpy import __version__ as np_version
        from pandas import __version__ as pandas_version
        from sklearn import __version__ as sklearn_version
        from plotly import __version__ as plotly_version

        try:
            from importlib.metadata import version

            hdbscan_version = version("hdbscan")
        except (ImportError, ModuleNotFoundError):
            hdbscan_version = None

        try:
            from umap import __version__ as umap_version
        except (ImportError, ModuleNotFoundError):
            umap_version = None

        try:
            from sentence_transformers import __version__ as sbert_version
        except (ImportError, ModuleNotFoundError):
            sbert_version = None

        try:
            from numba import __version__ as numba_version
        except (ImportError, ModuleNotFoundError):
            numba_version = None

        try:
            from transformers import __version__ as transformers_version
        except (ImportError, ModuleNotFoundError):
            transformers_version = None

        return {
            "Numpy": np_version,
            "HDBSCAN": hdbscan_version,
            "UMAP": umap_version,
            "Pandas": pandas_version,
            "Scikit-Learn": sklearn_version,
            "Sentence-transformers": sbert_version,
            "Transformers": transformers_version,
            "Numba": numba_version,
            "Plotly": plotly_version,
            "Python": platform.python_version(),
        }
    except Exception as e:
        return e


def load_safetensors(path):
    """Load safetensors and check whether it is installed."""
    try:
        import safetensors.numpy

        return safetensors.numpy.load_file(path)
    except ImportError:
        raise ValueError("`pip install safetensors` to load .safetensors")


def save_safetensors(path, tensors):
    """Save safetensors and check whether it is installed."""
    try:
        import safetensors.numpy

        safetensors.numpy.save_file(tensors, path)
    except ImportError:
        raise ValueError("`pip install safetensors` to save as .safetensors")
