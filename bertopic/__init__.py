from importlib.metadata import version
from typing import TYPE_CHECKING

from bertopic._config import get_output, set_output

if TYPE_CHECKING:
    from bertopic._bertopic import BERTopic

__version__ = version("bertopic")

__all__ = [
    "BERTopic",
    "get_output",
    "set_output",
]


def __getattr__(name: str):
    """Load `BERTopic` on first access so lightweight submodules stay fast to import."""
    if name == "BERTopic":
        from bertopic._bertopic import BERTopic

        globals()["BERTopic"] = BERTopic
        return BERTopic
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazily loaded public exports in `dir(bertopic)`."""
    return sorted({*globals(), *__all__})
