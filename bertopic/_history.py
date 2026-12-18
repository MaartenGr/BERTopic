"""Lightweight trajectory recording and undo snapshots for topic edits."""

from copy import copy
from dataclasses import replace
from functools import wraps
import inspect
from typing import Any

import numpy as np

from bertopic._topics import TopicMapping

_SKIP_PARAMS = {"self", "docs", "documents", "embeddings", "images", "audio", "video", "code", "topics"}
_KEPT_ATTRS = (
    "representation_model",
    "hdbscan_model",
    "top_n_words",
    "n_gram_range",
    "nr_topics",
    "_hierarchy",
)


def to_json(value: Any) -> Any:
    """Convert a method argument into a compact JSON-safe value.

    Arguments:
        value: Any argument value passed to a tracked edit method.

    Returns:
        A JSON-serializable value, or the value's class name for arbitrary objects.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (np.bool_, np.integer, np.floating, np.str_)):
        return value.item()
    if isinstance(value, (list, tuple, np.ndarray)):
        return [to_json(item) for item in value]
    if isinstance(value, dict):
        return {str(key): to_json(item) for key, item in value.items()}
    return type(value).__name__


def _snapshot(model: Any) -> dict[str, Any]:
    """Copy mutable topic and vectorizer shells while sharing arrays that are only ever rebound.

    Arguments:
        model: A fitted BERTopic instance.

    Returns:
        A dictionary of attribute names and shallow-copied values for rollback or undo.
    """
    topics = model._topics
    copied_topics = {
        topic_id: replace(topic, representations=topic.representations.copy())
        for topic_id, topic in topics.topics.items()
    }
    return {
        "_topics": replace(
            topics,
            topics=copied_topics,
            mapping=TopicMapping(topics.mapping._mapping.copy()),
            predictions=topics.predictions.copy(),
            history=topics.history.copy(),
        ),
        "vectorizer_model": copy(model.vectorizer_model),
        "ctfidf_model": copy(model.ctfidf_model),
        **{name: getattr(model, name) for name in _KEPT_ATTRS},
    }


def track_edit(method):
    """Snapshot state before a fitted-model edit, roll back on error, and record the step.

    Arguments:
        method: A BERTopic edit method to wrap.

    Returns:
        The wrapped method with its original call signature preserved.
    """
    signature = inspect.signature(method)

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        if not self._topics:
            return method(self, *args, **kwargs)

        # Snapshot before mutating so a failed edit leaves the model unchanged
        bound = signature.bind(self, *args, **kwargs).arguments
        state = _snapshot(self)
        try:
            result = method(self, *args, **kwargs)
        except Exception:
            vars(self).update(state)
            raise

        # Record compact JSON-safe arguments and omit raw corpus inputs
        params = {
            name: to_json(value)
            for name, value in bound.items()
            if name not in _SKIP_PARAMS and value is not None
        }
        # Summarize topic reassignments, split outputs, and renumbered counts
        if bound.get("topics") is not None:
            previous, current = state["_topics"].predictions, self._topics.predictions
            params["moved_documents"] = (
                sum(old != new for old, new in zip(previous, current))
                if len(previous) == len(current)
                else len(current)
            )
        if method.__name__ == "split_topics":
            params["new_topics"] = to_json(result)
        elif method.__name__ == "sort_topics":
            params["renumbered"] = sum(old != new for old, new in result.items())

        # Save the undo snapshot and append the step to the model history
        self._snapshots.append((method.__name__, state))
        self._topics.record(method.__name__, params)
        return result

    wrapper.__signature__ = signature
    return wrapper
