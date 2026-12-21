from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
import logging
import numpy as np
from scipy.sparse import csr_matrix


class Modality(str, Enum):
    """What a row is, which determines whether its source lives in `documents` or `media`."""

    TEXT = "text"
    CODE = "code"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


@dataclass
class Corpus:
    """Temporary container used to track the input and generated data during fitting.

    A row's source lives in exactly one place, and `modality` says where: `TEXT` and
    `CODE` rows are held in `documents` with no `media`, while `IMAGE`, `AUDIO` and
    `VIDEO` rows are held in `media` with `documents` carrying their text surrogate.
    A row may have both, which is how a captioned image is stored.

    Only `documents` feeds c-TF-IDF, so media rows without a surrogate yield blank
    keywords rather than an error.
    """

    # Input data
    documents: list[str] | np.ndarray = field(default_factory=list)
    media: list = field(default_factory=list)
    modality: list[Modality] | Modality | None = None
    topics: list[int] | np.ndarray | None = None
    embeddings: np.ndarray | None = None
    timestamps: list[str] | list[int] | np.ndarray | None = None
    classes: list[str] | list[int] | np.ndarray | None = None

    # Generated data
    umap_embeddings: np.ndarray = field(default_factory=lambda: np.array([]))
    y: list[int] | np.ndarray | None = None

    # For tracking ID mappings (e.g., during zero-shot)
    original_indices: np.ndarray | None = None

    # Which document each row belongs to.
    document_ids: np.ndarray | None = None

    def __post_init__(self):
        # For inference where a single document is passed as a string
        if isinstance(self.documents, str):
            self.documents = [self.documents]

        if isinstance(self.documents, np.ndarray):
            self.documents = self.documents.tolist()

        # Any other sequence of documents, such as a pandas Series, becomes a list
        self.documents = list(self.documents) if self.documents is not None else []

        if self.media is None:
            self.media = []

        # Every row appears in both channels, with an empty surrogate until one is made
        nr_rows = max(len(self.documents), len(self.media))
        self.documents = self.documents or [""] * nr_rows
        self.media = self.media or [None] * nr_rows

        # A single modality applies to every row
        if not isinstance(self.modality, list):
            self.modality = [self.modality or Modality.TEXT] * nr_rows

        if self.original_indices is None:
            self.original_indices = np.arange(nr_rows)
        else:
            self.original_indices = np.asarray(self.original_indices)

        # A row is currently a document.
        if self.document_ids is None:
            self.document_ids = np.asarray(self.original_indices)
        else:
            self.document_ids = np.asarray(self.document_ids)

        if self.topics is not None:
            self.topics = np.asarray(self.topics)

        if self.classes is not None:
            self.classes = np.asarray(self.classes)

        if self.y is not None:
            self.y = np.asarray(self.y)

        # Numbers stay numbers, as in 0.17, and anything else is a date
        if self.timestamps is not None:
            self.timestamps = np.asarray(self.timestamps)
            if not np.issubdtype(self.timestamps.dtype, np.number):
                self.timestamps = self.timestamps.astype("datetime64[ns]")

        check_documents_type(self.documents)
        check_embeddings_shape(self.embeddings, self.documents)
        self._validate_length("media", self.media)
        self._validate_length("modality", self.modality)
        self._validate_length("topics", self.topics)

        # Later assignments are guarded too, now that every channel is normalised
        self._initialized = True

    @classmethod
    def from_inputs(
        cls,
        documents: list[str] | str | None = None,
        images: list | None = None,
        audio: list | None = None,
        video: list | None = None,
        code: list[str] | None = None,
        **fields,
    ) -> "Corpus":
        """Build a corpus from the media arguments the public API accepts.

        Each media argument contributes its own rows carrying its own modality, so images
        and video side by side are two sets of rows rather than one ambiguous set.

        `documents` is the text channel, and its length decides what it means. Matching the
        media row count makes it their surrogate, which is how a captioned image becomes one
        row with both channels filled and one averaged embedding. Any other length makes it
        rows of its own, so unrelated text, images and audio can be modelled together. Code
        is text that c-TF-IDF can read directly, so it fills `documents` too, tagged `CODE`
        so an encoder can tell it apart.

        Rows of different modalities only share a vector space when one model embeds them
        all, so mixed input wants a joint encoder rather than one model per modality.

        Arguments:
            documents: Text, either standing alone or describing the media rows
            images: Image paths or images
            audio: Audio paths or clips
            video: Video paths or clips
            code: Source code, which is its own text surrogate
            **fields: Anything else `Corpus` takes, such as embeddings or timestamps
        """
        if isinstance(documents, str):
            documents = [documents]
        documents = list(documents) if documents is not None else []

        media_rows, modalities = [], []
        for items, modality in ((images, Modality.IMAGE), (audio, Modality.AUDIO), (video, Modality.VIDEO)):
            if items is not None and len(items) > 0:
                media_rows.extend(items)
                modalities.extend([modality] * len(items))

        # Documents describe the media rows when the counts line up, and are rows of their own otherwise
        if media_rows and len(documents) == len(media_rows):
            logging.getLogger("BERTopic").info(
                f"Corpus - Pairing {len(documents)} documents with {len(media_rows)} media rows and "
                "averaging their embeddings, since the counts match."
            )
            surrogates = documents
        else:
            surrogates = [""] * len(media_rows)
            media_rows.extend([None] * len(documents))
            modalities.extend([Modality.TEXT] * len(documents))
            surrogates.extend(documents)

        if code:
            surrogates.extend(code)
            media_rows.extend([None] * len(code))
            modalities.extend([Modality.CODE] * len(code))

        return cls(documents=surrogates, media=media_rows, modality=modalities, **fields)

    def topic_ids(self, outliers: bool = True) -> list[int]:
        """Return the sorted unique topic IDs in this corpus."""
        if self.topics is None:
            return []
        return sorted({int(topic) for topic in self.topics if outliers or topic != -1})

    def group_documents_by_topic(self) -> dict[int, str]:
        """Group documents by their assigned topic."""
        grouped = defaultdict(list)
        for doc, topic in zip(self.documents, self.topics):
            grouped[int(topic)].append(doc)

        # Aggregate documents per topic into a single string
        aggregated = {topic: " ".join(docs) for topic, docs in grouped.items()}
        return dict(sorted(aggregated.items()))

    def average_embeddings_by_topic(self) -> dict[int, np.ndarray]:
        """Average embeddings by their assigned topic."""
        if self.embeddings is None:
            raise ValueError("Embeddings are not available to average by topic.")

        grouped = defaultdict(list)
        for index, topic in enumerate(self.topics):
            grouped[int(topic)].append(index)

        # Average embeddings per topic, which also works for sparse embeddings
        averaged = {topic: self.embeddings[indices].mean(axis=0) for topic, indices in grouped.items()}
        return dict(sorted(averaged.items()))

    def _select(self, indices: Sequence[int]) -> "Corpus":
        """Return a new Corpus containing the rows at `indices`, in the given order."""
        index_list = [int(index) for index in indices]
        index_array = np.asarray(index_list, dtype=int)
        return Corpus(
            documents=[self.documents[index] for index in index_list],
            media=[self.media[index] for index in index_list],
            modality=[self.modality[index] for index in index_list],
            topics=np.asarray(self.topics)[index_array] if self.topics is not None else None,
            embeddings=self.embeddings[index_array] if self.embeddings is not None else None,
            timestamps=self.timestamps[index_array] if self.timestamps is not None else None,
            classes=self.classes[index_array] if self.classes is not None else None,
            umap_embeddings=(
                self.umap_embeddings[index_array] if self.umap_embeddings.shape[0] > 0 else np.array([])
            ),
            y=np.asarray(self.y)[index_array] if self.y is not None else None,
            original_indices=self.original_indices[index_array],
            document_ids=self.document_ids[index_array],
        )

    def sort_by_timestamps(self) -> "Corpus":
        """Return a copy of the corpus sorted by timestamps in ascending order."""
        if self.timestamps is None:
            raise ValueError("Timestamps are not available to sort the corpus.")

        return self._select(np.argsort(self.timestamps))

    def get_corpus_by_indices(self, indices: Sequence[int]) -> "Corpus":
        """Return a Corpus containing the rows at `indices`, in ascending index order."""
        return self._select(sorted(indices))

    def get_topic(self, topic_id: int, nr_samples: int | None = None, with_text: bool = False) -> "Corpus":
        """Return a Corpus containing only rows assigned to `topic_id`.

        Arguments:
            topic_id: The topic ID to filter by.
            nr_samples: The number of rows to randomly sample for the topic.
            with_text: Whether to keep only the rows that have text, before any sampling.
        """
        filtered_indices = [index for index, topic in enumerate(self.topics) if topic == topic_id]
        if with_text:
            filtered_indices = [index for index in filtered_indices if self.documents[index]]

        # Sample rows when above the limit, seeded so that representative documents
        # and any LLM representation built from them repeat across runs
        if nr_samples is not None and len(filtered_indices) > nr_samples:
            sampled_indices = np.random.default_rng(42).choice(
                len(filtered_indices), size=nr_samples, replace=False
            )
            filtered_indices = [filtered_indices[index] for index in sampled_indices]

        return self._select(filtered_indices)

    @property
    def nr_documents(self) -> int:
        """How many distinct documents these rows came from, which equals the row count
        until something starts splitting documents into several rows.
        """
        return len(np.unique(self.document_ids))

    def __len__(self):
        return len(self.documents)

    def _validate_length(self, name: str, value) -> None:
        """Checks that the length of the value matches the number of documents."""
        if value is None:
            return

        # Sparse embeddings have a number of rows, but no len()
        nr_rows = value.shape[0] if hasattr(value, "shape") else len(value)
        if nr_rows != len(self.documents):
            raise ValueError(
                f"Length of {name} ({nr_rows}) does not match number of documents ({len(self.documents)})"
            )

    def __setattr__(self, name: str, value) -> None:
        """Whenever we update a per-row field after construction, validate its length."""
        if name in ("embeddings", "media", "modality", "topics", "document_ids") and getattr(
            self, "_initialized", False
        ):
            self._validate_length(name, value)
        super().__setattr__(name, value)


def check_documents_type(documents):
    """Check whether the input documents are indeed a list of strings."""
    if not isinstance(documents, list):
        raise TypeError("The input documents needs to be a flat list of strings.")
    else:
        if len(documents) > 0 and not isinstance(documents[0], str):
            raise TypeError("Make sure that each document is a valid string.")


def check_embeddings_shape(embeddings, docs):
    """Check if the embeddings have the correct shape."""
    if embeddings is not None:
        if not any([isinstance(embeddings, np.ndarray), isinstance(embeddings, csr_matrix)]):
            raise ValueError(
                "Make sure to input embeddings as a numpy array or scipy.sparse.csr.csr_matrix. "
            )
        else:
            if embeddings.shape[0] != len(docs):
                raise ValueError(
                    "Make sure that the embeddings are a numpy array with shape: "
                    "(len(docs), vector_dim) where vector_dim is the dimensionality "
                    "of the vector embeddings. "
                )
