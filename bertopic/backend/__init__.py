from importlib import import_module
from typing import TYPE_CHECKING

from bertopic._utils import NotInstalled
from ._base import BaseEmbedder
from ._utils import languages

if TYPE_CHECKING:
    from bertopic.backend._cohere import CohereBackend
    from bertopic.backend._fastembed import FastEmbedBackend
    from bertopic.backend._langchain import LangChainBackend
    from bertopic.backend._model2vec import Model2VecBackend
    from bertopic.backend._multimodal import MultiModalBackend
    from bertopic.backend._openai import OpenAIBackend

_OPTIONAL = {
    "OpenAIBackend": ("_openai", "OpenAI", "OpenAI", "`pip install openai` \n\n"),
    "CohereBackend": ("_cohere", "Cohere", "Cohere", "`pip install cohere` \n\n"),
    "MultiModalBackend": ("_multimodal", "Vision", "Vision", "`pip install bertopic[vision]` \n\n"),
    "Model2VecBackend": ("_model2vec", "Model2Vec", "Model2Vec", "`pip install model2vec` \n\n"),
    "FastEmbedBackend": ("_fastembed", "FastEmbed", "FastEmbed", "`pip install fastembed` \n\n"),
    "LangChainBackend": ("_langchain", "LangChain", "LangChain", "`pip install langchain` \n\n"),
}

__all__ = [
    "BaseEmbedder",
    "CohereBackend",
    "FastEmbedBackend",
    "LangChainBackend",
    "Model2VecBackend",
    "MultiModalBackend",
    "OpenAIBackend",
    "languages",
]


def __getattr__(name: str):
    """Load optional backends on first access so importing BERTopic stays fast."""
    if name not in _OPTIONAL:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, tool, dep, custom_msg = _OPTIONAL[name]
    try:
        backend = getattr(import_module(f"{__name__}.{module_name}"), name)
    except Exception:
        backend = NotInstalled(tool, dep, custom_msg=custom_msg)
    globals()[name] = backend
    return backend


def __dir__() -> list[str]:
    """Include lazily loaded public exports in `dir(bertopic.backend)`."""
    return sorted({*globals(), *__all__})
