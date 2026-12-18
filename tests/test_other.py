import copy
import subprocess
import sys
import textwrap

import pytest

from bertopic import BERTopic

try:
    from plotly.graph_objects import Figure
except ImportError:
    Figure = None


def test_load_save_model():
    model = BERTopic(language="Dutch", embedding_model=None)
    model.save("test", serialization="pickle")
    loaded_model = BERTopic.load("test")
    assert type(model) is type(loaded_model)
    assert model.language == loaded_model.language
    assert model.embedding_model == loaded_model.embedding_model
    assert model.top_n_words == loaded_model.top_n_words


@pytest.mark.parametrize(
    "pickled",
    [
        # A pickle from 0.17.4 holds its TopicMapper, a class that 1.0 no longer has,
        b"cbertopic._bertopic\nTopicMapper\n.",
        # and can hold a VisualRepresentation, from a module that 1.0 no longer has
        b"cbertopic.representation._visual\nVisualRepresentation\n.",
    ],
)
def test_load_a_model_pickled_before_1_0(tmp_path, pickled):
    path = tmp_path / "model"
    path.write_bytes(pickled)
    with pytest.raises(ValueError, match="safetensors"):
        BERTopic.load(path)


def test_get_params():
    model = BERTopic()
    params = model.get_params()
    assert not params["embedding_model"]
    assert not params["low_memory"]
    assert not params["nr_topics"]
    assert params["n_gram_range"] == (1, 1)
    assert params["min_topic_size"] == 10
    assert params["language"] == "english"


@pytest.mark.parametrize("model", [("base_topic_model")])
def test_no_plotly(model, request):
    topic_model = copy.deepcopy(request.getfixturevalue(model))
    try:
        out = topic_model.visualize_topics()
        assert isinstance(out, Figure) if Figure else False
    except ImportError as e:
        assert "Plotly is required to use" in str(e)


def test_importing_bertopic_defers_heavy_dependencies(tmp_path):
    # Shadow optional packages so missing and broken imports behave the same regardless of environment
    stubs = {
        "fastembed": "raise ModuleNotFoundError(\"No module named 'fastembed'\")",
        "spacy": "raise ModuleNotFoundError(\"No module named 'spacy'\")",
        "ollama": "raise AttributeError('broken ollama')",
    }
    for package, body in stubs.items():
        package_dir = tmp_path / package
        package_dir.mkdir()
        (package_dir / "__init__.py").write_text(body)

    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {str(tmp_path)!r})

        import bertopic
        assert "bertopic._bertopic" not in sys.modules
        assert "BERTopic" in dir(bertopic)
        assert not hasattr(bertopic, "DoesNotExist")
        assert "bertopic._bertopic" not in sys.modules

        from bertopic import BERTopic
        import bertopic.backend as backend
        import bertopic.representation as representation
        from bertopic._utils import NotInstalled

        heavy = ("torch", "transformers", "sentence_transformers", "umap", "numba", "great_tables")
        loaded = [name for name in heavy if name in sys.modules]
        assert not loaded, f"Loaded on import: {{loaded}}"
        assert isinstance(BERTopic, type)

        for module in (backend, representation):
            assert set(module.__all__) <= set(dir(module))
            assert not hasattr(module, "DoesNotExist")
        loaded = [name for name in heavy if name in sys.modules]
        assert not loaded, f"Loaded by dir(): {{loaded}}"

        assert isinstance(backend.FastEmbedBackend, NotInstalled)
        assert "pip install fastembed" in backend.FastEmbedBackend.msg
        assert isinstance(representation.PartOfSpeech, NotInstalled)
        assert "pip install bertopic[spacy]" in representation.PartOfSpeech.msg
        assert isinstance(representation.Ollama, NotInstalled)
        assert "broken ollama" in representation.Ollama.msg

        for export in (
            backend.CohereBackend,
            backend.MultiModalBackend,
            representation.LangChain,
            representation.TextGeneration,
            representation.ZeroShotClassification,
            representation.MultiModalRepresentation,
        ):
            assert isinstance(export, type), export

        assert "MultiModalBackend" in backend.__dict__
        assert "TextGeneration" in representation.__dict__
        for module in (backend, representation):
            for name in module.__all__:
                getattr(module, name)
        """
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
