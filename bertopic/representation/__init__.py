from importlib import import_module
from typing import TYPE_CHECKING

from bertopic._utils import NotInstalled
from bertopic.representation._cohere import Cohere
from bertopic.representation._base import BaseRepresentation
from bertopic.representation._keybert import KeyBERTInspired
from bertopic.representation._mmr import MaximalMarginalRelevance

if TYPE_CHECKING:
    from bertopic.representation._langchain import LangChain
    from bertopic.representation._litellm import LiteLLM
    from bertopic.representation._llamacpp import LlamaCPP
    from bertopic.representation._multimodal import MultiModalRepresentation
    from bertopic.representation._ollama import Ollama
    from bertopic.representation._openai import OpenAI
    from bertopic.representation._pos import PartOfSpeech
    from bertopic.representation._textgeneration import TextGeneration
    from bertopic.representation._zeroshot import ZeroShotClassification

_OPTIONAL = {
    "LlamaCPP": ("_llamacpp", "llama.cpp", "llama-cpp-python", "`pip install llama-cpp-python` \n\n"),
    "TextGeneration": (
        "_textgeneration",
        "TextGeneration",
        "transformers",
        "`pip install bertopic` without `--no-deps` \n\n",
    ),
    "ZeroShotClassification": (
        "_zeroshot",
        "ZeroShotClassification",
        "transformers",
        "`pip install bertopic` without `--no-deps` \n\n",
    ),
    "OpenAI": ("_openai", "OpenAI", "openai", "`pip install openai` \n\n"),
    "Ollama": ("_ollama", "Ollama", "ollama", "`pip install ollama` \n\n"),
    "LiteLLM": ("_litellm", "LiteLLM", "litellm", "`pip install litellm` \n\n"),
    "LangChain": ("_langchain", "langchain", "langchain", "`pip install langchain` \n\n"),
    "PartOfSpeech": ("_pos", "Part of Speech with Spacy", "spacy", None),
    "MultiModalRepresentation": ("_multimodal", "a multimodal representation model", "vision", None),
}

__all__ = [
    "BaseRepresentation",
    "Cohere",
    "KeyBERTInspired",
    "LangChain",
    "LiteLLM",
    "LlamaCPP",
    "MaximalMarginalRelevance",
    "MultiModalRepresentation",
    "Ollama",
    "OpenAI",
    "PartOfSpeech",
    "TextGeneration",
    "ZeroShotClassification",
]


def __getattr__(name: str):
    """Load optional representation models on first access so importing BERTopic stays fast."""
    if name not in _OPTIONAL:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, tool, dep, custom_msg = _OPTIONAL[name]
    try:
        representation = getattr(import_module(f"{__name__}.{module_name}"), name)
    except Exception:
        representation = NotInstalled(tool, dep, custom_msg=custom_msg)
    globals()[name] = representation
    return representation


def __dir__() -> list[str]:
    """Include lazily loaded public exports in `dir(bertopic.representation)`."""
    return sorted({*globals(), *__all__})
