import copy
import inspect
import sys
import types

import pytest
from transformers.pipelines.base import Pipeline

from bertopic.representation import LangChain, TextGeneration
from bertopic.representation._prompts import DEFAULT_CHAT_PROMPT


@pytest.mark.parametrize(
    "name, build",
    [
        ("_openai", lambda module, **kwargs: module.OpenAI(None, **kwargs)),
        ("_ollama", lambda module, **kwargs: module.Ollama("gemma4:e4b-it-qat", **kwargs)),
        ("_cohere", lambda module, **kwargs: module.Cohere(None, **kwargs)),
        ("_litellm", lambda module, **kwargs: module.LiteLLM("gpt-6-luna", **kwargs)),
        ("_llamacpp", lambda module, **kwargs: module.LlamaCPP(module.Llama(), **kwargs)),
    ],
)
def test_a_json_schema_stays_with_its_own_instance(name, build, stand_in_clients):
    module = stand_in_clients(f"bertopic.representation.{name}")
    plain = build(module)
    build(module, json_schema=True)

    # The plain instance sends no schema, although one was built with it afterwards
    assert "topic_label" not in str(plain.generator_kwargs)


def test_ollama_sends_a_format_only_when_given_one(stand_in_clients):
    module = stand_in_clients("bertopic.representation._ollama")

    # ollama-python rejects False as a format, so none is sent without a schema, and a user's own is kept
    assert "format" not in module.Ollama("gemma4:e4b-it-qat").generator_kwargs
    own_format = module.Ollama("gemma4:e4b-it-qat", generator_kwargs={"format": "json"}).generator_kwargs
    assert own_format["format"] == "json"


def test_openai_strict_schema_allows_no_other_properties(stand_in_clients):
    module = stand_in_clients("bertopic.representation._openai")
    json_schema = module.OpenAI(None, json_schema=True).generator_kwargs["response_format"]["json_schema"]
    assert json_schema["strict"]
    assert json_schema["schema"]["additionalProperties"] is False


@Pipeline.register
class Continuation:
    """A text-generation pipeline that continues every prompt with the same label."""

    tokenizer = types.SimpleNamespace(chat_template=None)

    def __call__(self, prompt, **kwargs):
        return [{"generated_text": f"{prompt} space exploration"}]


def test_text_generation_prompts_with_keywords_only(kmeans_pca_topic_model, documents):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    representation_model = TextGeneration(Continuation())
    topic_model.update_topics(documents, representation_model=representation_model)

    # A completion model such as gpt2 reads 1,024 positions, so the default prompt leaves the documents out
    assert all(len(prompt.split()) < 100 for prompt in representation_model.prompts_)
    assert {topic_model.get_topic(topic)[0][0] for topic in topic_model.topic_sizes_} == {"space exploration"}


@Pipeline.register
class ChatPipeline:
    """A text-generation pipeline for a chat model, which answers a conversation as transformers does."""

    tokenizer = types.SimpleNamespace(chat_template="{{ messages }}")

    def __init__(self, answer="Space"):
        self.answer = answer
        self.conversations = []

    def __call__(self, messages, return_full_text=True, **kwargs):
        self.conversations.append(messages)

        # The answer is a message only within the full conversation, and an empty one has no content
        reply = {"role": "assistant", "content": self.answer} if self.answer else {"role": "assistant"}
        return [{"generated_text": [*messages, reply] if return_full_text else self.answer}]


@pytest.mark.parametrize("pipeline_kwargs", [{}, {"return_full_text": False}])
def test_text_generation_sends_a_chat_model_messages(pipeline_kwargs, kmeans_pca_topic_model, documents):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    generator = ChatPipeline()
    representation_model = TextGeneration(generator, pipeline_kwargs=pipeline_kwargs)
    topic_model.update_topics(documents, representation_model=representation_model)

    # A chat model is asked like the other LLMs, and the pipeline writes the prompt in its chat template
    assert representation_model.prompt == DEFAULT_CHAT_PROMPT
    sent = [conversation[0]["content"] for conversation in generator.conversations]
    assert sent == representation_model.prompts_
    assert {topic_model.get_topic(topic)[0][0] for topic in topic_model.topic_sizes_} == {"Space"}


def test_text_generation_marks_a_chat_answer_without_a_label(kmeans_pca_topic_model, documents):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    with pytest.warns(UserWarning, match="no label"):
        topic_model.update_topics(documents, representation_model=TextGeneration(ChatPipeline(answer="")))
    assert {topic_model.get_topic(topic)[0][0] for topic in topic_model.topic_sizes_} == {"No label returned"}


class ReasoningChatModel:
    """A chat model that answers with a reasoning block before its text, as LangChain messages hold them."""

    def invoke(self, messages, **kwargs):
        content = [
            {"type": "reasoning", "reasoning": "These are about space."},
            {"type": "text", "text": "topic: Space"},
        ]
        return types.SimpleNamespace(content=content, text="topic: Space")


def test_langchain_reads_the_text_of_content_blocks(kmeans_pca_topic_model, documents):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    topic_model.update_topics(documents, representation_model=LangChain(ReasoningChatModel()))
    assert {topic_model.get_topic(topic)[0][0] for topic in topic_model.topic_sizes_} == {"Space"}


def test_litellm_retries_a_rate_limit(stand_in_clients, monkeypatch):
    module = stand_in_clients("bertopic.representation._litellm")
    attempts = []

    def completion(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise sys.modules["litellm"].RateLimitError("Too many requests")
        return {"choices": [{"message": {"content": "topic: Space"}}]}

    monkeypatch.setattr(module, "completion", completion)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    response = module.chat_completions_with_backoff(model="gpt-6-luna", messages=[])

    assert len(attempts) == 2
    assert response["choices"][0]["message"]["content"] == "topic: Space"


@Pipeline.register
class StandInLLM:
    """Answers each prompt in the shape every client library uses, and records the prompts it was sent.

    `answer` maps a prompt's position to its answer, so a test can leave one topic without a label.
    """

    tokenizer = types.SimpleNamespace(chat_template=None)

    def __init__(self, answer=lambda index: "Space"):
        self.answer = answer
        self.prompts = []

    def _reply(self, prompt):
        self.prompts.append(prompt)
        return self.answer(len(self.prompts) - 1)

    @property
    def openai_client(self):
        """An OpenAI client whose chat.completions.create answers through this stand-in."""
        completions = types.SimpleNamespace(create=self.openai_create)
        return types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions))

    def openai_create(self, messages, **kwargs):
        message = types.SimpleNamespace(content=self._reply(messages[-1]["content"]))
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    def chat(self, messages, **kwargs):  # Cohere
        text = types.SimpleNamespace(text=self._reply(messages[-1]["content"]))
        return types.SimpleNamespace(message=types.SimpleNamespace(content=[text]))

    def ollama_chat(self, messages, **kwargs):
        message = types.SimpleNamespace(content=self._reply(messages[-1]["content"]))
        return types.SimpleNamespace(message=message)

    def completion(self, messages, **kwargs):  # LiteLLM, and llama.cpp's create_chat_completion
        return {"choices": [{"message": {"content": self._reply(messages[-1]["content"])}}]}

    create_chat_completion = completion

    def invoke(self, messages, **kwargs):  # LangChain
        return types.SimpleNamespace(content=self._reply(messages[-1]["content"]))

    def with_structured_output(self, schema):  # LangChain with a JSON schema
        return types.SimpleNamespace(
            invoke=lambda messages, **kwargs: {"topic_label": self.invoke(messages).content}
        )

    def __call__(self, prompt, **kwargs):  # a transformers pipeline
        return [{"generated_text": prompt + self._reply(prompt)}]


LLM_REPRESENTATIONS = ["OpenAI", "Ollama", "Cohere", "LiteLLM", "LlamaCPP", "LangChain", "TextGeneration"]


def build(name, load, llm, **kwargs):
    """An LLM representation sending its requests to the stand-in, wherever its library would send them."""
    module = load(f"bertopic.representation._{name.lower()}")
    vars(module).update(chat=llm.ollama_chat, completion=llm.completion, Llama=StandInLLM)
    clients = {"OpenAI": llm.openai_client, "Ollama": "gemma4:e4b-it-qat", "LiteLLM": "gpt-6-luna"}
    return getattr(module, name)(clients.get(name, llm), **kwargs)


@pytest.mark.parametrize(
    "name, kwargs", [(name, {}) for name in LLM_REPRESENTATIONS] + [("LangChain", {"json_schema": True})]
)
def test_every_llm_representation_labels_its_topics(
    name, kwargs, stand_in_clients, kmeans_pca_topic_model, documents
):
    llm = StandInLLM()
    representation_model = build(name, stand_in_clients, llm, **kwargs)
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    topic_model.update_topics(documents, representation_model=representation_model)

    # Each topic is asked for once, with the prompt that was built for it, and labelled with the answer
    assert llm.prompts == representation_model.prompts_
    assert len(llm.prompts) == len(topic_model.topic_sizes_)
    assert {topic_model.get_topic(topic)[0][0] for topic in topic_model.topic_sizes_} == {"Space"}


@pytest.mark.parametrize("name", LLM_REPRESENTATIONS)
def test_an_answer_without_a_label_is_marked(name, stand_in_clients, kmeans_pca_topic_model, documents):
    # The first topic's answer holds nothing, as when a provider withholds it
    llm = StandInLLM(answer=lambda index: "" if index == 0 else "Space")
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    with pytest.warns(UserWarning, match="no label"):
        topic_model.update_topics(documents, representation_model=build(name, stand_in_clients, llm))

    labels = [topic_model.get_topic(topic)[0][0] for topic in topic_model.topic_sizes_]
    assert sorted(labels) == ["No label returned"] + ["Space"] * (len(labels) - 1)


def refusal(code):
    """An answer that refuses the first prompt with an OpenAI error carrying this code."""

    def answer(index):
        if index == 0:
            error = sys.modules["openai"].BadRequestError("The prompt was refused")
            error.code = code
            raise error
        return "Space"

    return answer


def test_openai_marks_a_prompt_refused_for_its_content(stand_in_clients, kmeans_pca_topic_model, documents):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    representation_model = build("OpenAI", stand_in_clients, StandInLLM(refusal("content_filter")))
    with pytest.warns(UserWarning, match="no label"):
        topic_model.update_topics(documents, representation_model=representation_model)
    assert "No label returned" in {topic_model.get_topic(topic)[0][0] for topic in topic_model.topic_sizes_}

    # Any other bad request still stops the fit
    representation_model = build("OpenAI", stand_in_clients, StandInLLM(refusal("invalid_request")))
    with pytest.raises(sys.modules["openai"].BadRequestError):
        topic_model.update_topics(documents, representation_model=representation_model)


def test_documents_are_fetched_only_when_the_prompt_uses_them(
    stand_in_clients, kmeans_pca_topic_model, documents, monkeypatch
):
    topic_model = copy.deepcopy(kmeans_pca_topic_model)
    representation_model = build(
        "OpenAI", stand_in_clients, StandInLLM(), prompt="Keywords: [KEYWORDS]", nr_docs=7
    )
    extract, requested = topic_model._extract_representative_docs, []

    def recording_extract(**kwargs):
        requested.append(kwargs["nr_repr_docs"])
        return extract(**kwargs)

    monkeypatch.setattr(topic_model, "_extract_representative_docs", recording_extract)
    topic_model.update_topics(documents, representation_model=representation_model)

    # Only BERTopic's own representative documents were extracted, not seven per topic for the prompt
    assert 7 not in requested


@pytest.mark.parametrize("name", ["Cohere", "LiteLLM", "LlamaCPP"])
def test_a_response_format_without_a_schema_is_kept(name, stand_in_clients):
    response_format = {"type": "text"}
    representation_model = build(
        name, stand_in_clients, StandInLLM(), generator_kwargs={"response_format": response_format}
    )
    assert representation_model.generator_kwargs["response_format"] == response_format


# 0.17.4's positional parameters, which keep their places in 1.0. LlamaCPP's pipeline_kwargs became
# generator_kwargs and LangChain's chain became model, each in the same place
LLM_POSITIONAL_0_17 = {
    "_openai.OpenAI": "client model prompt system_prompt generator_kwargs delay_in_seconds "
    "exponential_backoff nr_docs diversity doc_length tokenizer",
    "_cohere.Cohere": "client model prompt system_prompt delay_in_seconds nr_docs diversity doc_length "
    "tokenizer",
    "_litellm.LiteLLM": "model prompt generator_kwargs delay_in_seconds exponential_backoff nr_docs "
    "diversity",
    "_llamacpp.LlamaCPP": "model prompt system_prompt generator_kwargs nr_docs diversity doc_length "
    "tokenizer",
    "_langchain.LangChain": "model prompt nr_docs diversity doc_length tokenizer",
}


@pytest.mark.parametrize("name", LLM_POSITIONAL_0_17)
def test_llm_positional_parameters_keep_their_0_17_places(name, stand_in_clients):
    # Parameters added since 0.17 are keyword-only, so a positional call written for 0.17 binds as it did
    positional = LLM_POSITIONAL_0_17[name].split()
    module, class_name = name.split(".")
    representation = getattr(stand_in_clients(f"bertopic.representation.{module}"), class_name)
    parameters = inspect.signature(representation.__init__).parameters.values()
    names = [parameter.name for parameter in parameters if parameter.kind == parameter.POSITIONAL_OR_KEYWORD]
    assert names[1 : len(positional) + 1] == positional


def _fit_tiny_llm(stand_in_clients, nr_topics=None):
    """Fit a tiny 6-topic deterministic model with an indexed stand-in LLM."""
    import numpy as np

    from bertopic import BERTopic
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    groups = [
        (-1, ["random noise chatter", "misc unrelated text"], [0.2, 0.2, 0.2, 0.2, 0.2]),
        (
            0,
            [
                "space shuttle launch orbit",
                "nasa rocket planet mission",
                "moon satellite astronaut flight",
                "mars spacecraft booster launch",
            ],
            [1.0, 0.0, 0.0, 0.0, 0.0],
        ),
        (
            1,
            ["hockey puck ice skates", "goalie rink arena match", "team goals stadium hockey"],
            [0.98, 0.2, 0.0, 0.0, 0.0],
        ),
        (
            2,
            ["garden flowers soil rain", "trees forest leaves spring", "plants roots petals bloom"],
            [0.0, 0.0, 1.0, 0.0, 0.0],
        ),
        (3, ["violin piano concert symphony", "melody rhythm jazz guitar"], [0.0, 0.0, 0.0, 1.0, 0.0]),
        (4, ["coffee espresso roast beans", "latte mug cafe brew"], [0.0, 0.0, 0.0, 0.0, 1.0]),
    ]
    docs, topics, embeddings = [], [], []
    for topic_id, topic_docs, vector in groups:
        docs.extend(topic_docs)
        topics.extend([topic_id] * len(topic_docs))
        embeddings.extend([vector] * len(topic_docs))

    llm = StandInLLM(answer=lambda index: f"LLM {index}")
    rep = build("OpenAI", stand_in_clients, llm)
    model = BERTopic(
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=BaseCluster(),
        nr_topics=nr_topics,
        representation_model=rep,
    ).fit(docs, embeddings=np.array(embeddings, dtype=float), y=topics)
    return model, docs, llm, rep


def _topic_labels(topic_model):
    """Map each topic ID to its Main label string."""
    return {topic_id: topic_model.get_topic(topic_id)[0][0] for topic_id in topic_model.topic_sizes_}


def test_merge_topics_calls_the_llm_only_for_merged_topics(stand_in_clients):
    """Merging topics recomputes c-TF-IDF globally but only prompts the LLM for merged topics."""
    model, docs, llm, _ = _fit_tiny_llm(stand_in_clients)
    assert len(llm.prompts) == 6
    initial = _topic_labels(model)

    # Merge [1, 2] (size 6 > 4), so the merged topic moves to 0 and untouched topics renumber
    model.merge_topics(docs, [1, 2])
    assert len(llm.prompts) == 7
    assert model.c_tf_idf_.shape[0] == 5
    after_first = _topic_labels(model)
    assert after_first == {-1: initial[-1], 0: "LLM 6", 1: initial[0], 2: initial[3], 3: initial[4]}

    # Merge two groups at once, including one into the outlier topic (-1)
    model.merge_topics(docs, [[1, 2], [-1, 3]])
    assert len(llm.prompts) == 9
    after_second = _topic_labels(model)
    assert after_first[0] in after_second.values()
    assert after_second[-1] in {"LLM 7", "LLM 8"}

    # Merging a single topic is rejected and makes zero LLM calls
    with pytest.raises(ValueError, match="at least 2"):
        model.merge_topics(docs, [0])
    assert len(llm.prompts) == 9


def test_reduce_topics_calls_the_llm_only_for_merged_topics(stand_in_clients):
    """Initial fit with `nr_topics` labels every topic; post-fit `reduce_topics` labels only merged ones."""
    # Initial fit with nr_topics must still label every surviving topic
    fit_model, _, fit_llm, _ = _fit_tiny_llm(stand_in_clients, nr_topics=5)
    assert len(fit_llm.prompts) == 5
    assert all(label.startswith("LLM ") for label in _topic_labels(fit_model).values())

    # Post-fit integer reduction merges only the two closest topics (0 and 1)
    model, docs, llm, _ = _fit_tiny_llm(stand_in_clients)
    initial = _topic_labels(model)
    model.reduce_topics(docs, nr_topics=5)
    assert len(llm.prompts) == 7
    after_reduce = _topic_labels(model)
    assert "LLM 6" in after_reduce.values()
    assert {initial[-1], initial[2], initial[3], initial[4]} <= set(after_reduce.values())

    # No-op reduction (nr_topics >= current count) makes zero LLM calls
    model.reduce_topics(docs, nr_topics=100)
    assert len(llm.prompts) == 7

    # Post-fit auto reduction only labels topics merged by HDBSCAN
    auto_model, docs, auto_llm, _ = _fit_tiny_llm(stand_in_clients)
    before_auto = _topic_labels(auto_model)
    auto_model.reduce_topics(docs, nr_topics="auto")
    after_auto = _topic_labels(auto_model)
    new_labels = set(after_auto.values()) - set(before_auto.values())
    assert len(auto_llm.prompts) == 6 + len(new_labels)
    assert len(new_labels) < len(after_auto)


def test_update_topics_calls_the_llm_only_for_changed_topics(stand_in_clients):
    """Moving rows updates only affected topics; changing representation settings updates every topic."""
    from sklearn.feature_extraction.text import CountVectorizer

    from bertopic.vectorizers import ClassTfidfTransformer

    model, docs, llm, rep = _fit_tiny_llm(stand_in_clients)
    initial = _topic_labels(model)

    # Move one outlier row from -1 to topic 2: only -1 and 2 changed
    moved = list(model.topics_)
    moved[0] = 2
    model.update_topics(docs, topics=moved)
    assert len(llm.prompts) == 8
    after_move = _topic_labels(model)
    assert {after_move[-1], after_move[2]} == {"LLM 6", "LLM 7"}
    assert all(after_move[topic_id] == initial[topic_id] for topic_id in (0, 1, 3, 4))

    # Move the last outlier row from -1 to topic 3 so -1 disappears: only topic 3 changed
    no_outliers = list(model.topics_)
    no_outliers[1] = 3
    model.update_topics(docs, topics=no_outliers)
    assert len(llm.prompts) == 9
    assert _topic_labels(model)[3] == "LLM 8"
    assert _topic_labels(model)[0] == initial[0]

    # Passing unchanged topic assignments makes zero LLM calls
    same_topics = list(model.topics_)
    model.update_topics(docs, topics=same_topics)
    assert len(llm.prompts) == 9

    # Omitting topics or changing any representation parameter reruns every surviving topic (5)
    for kwargs in (
        {},
        {"topics": same_topics, "n_gram_range": (1, 2)},
        {"topics": same_topics, "vectorizer_model": CountVectorizer()},
        {"topics": same_topics, "ctfidf_model": ClassTfidfTransformer()},
        {"topics": same_topics, "top_n_words": 5},
        {"topics": same_topics, "representation_model": rep},
    ):
        before = len(llm.prompts)
        model.update_topics(docs, **kwargs)
        assert len(llm.prompts) == before + 5


def test_split_topics_calls_the_llm_only_for_the_new_topics(stand_in_clients):
    """Splitting a topic prompts the LLM only for the newly created sub-topics."""
    import numpy as np

    from bertopic import BERTopic
    from bertopic.cluster import BaseCluster
    from bertopic.dimensionality import BaseDimensionalityReduction

    docs = [
        "space shuttle launch orbit",
        "nasa rocket planet mission",
        "moon satellite astronaut flight",
        "hockey puck ice skates",
        "goalie rink arena match",
        "team goals stadium hockey",
        "garden flowers soil rain",
        "trees forest leaves spring",
        "plants roots petals bloom",
        "shrubs grass lawn sunlight",
    ]
    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.98, 0.05, 0.0],
            [0.97, 0.0, 0.05],
            [0.0, 1.0, 0.0],
            [0.05, 0.98, 0.0],
            [0.0, 0.97, 0.05],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    )
    llm = StandInLLM(answer=lambda index: f"LLM {index}")
    model = BERTopic(
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=BaseCluster(),
        representation_model=build("OpenAI", stand_in_clients, llm),
    ).fit(docs, embeddings=embeddings, y=[0] * 6 + [1] * 4)
    assert len(llm.prompts) == 2
    untouched_label = _topic_labels(model)[1]

    new_ids = model.split_topics(docs, topics_to_split=0, nr_topics=2, embeddings=embeddings)
    assert len(llm.prompts) == 4
    labels = _topic_labels(model)
    assert {labels[topic_id] for topic_id in new_ids} == {"LLM 2", "LLM 3"}
    assert untouched_label in labels.values()
