import pytest
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel

from askharry.chat.generation import LlmAnswerGenerator, format_context
from askharry.chat.graph import NOT_FOUND, build_graph
from askharry.chat.retrieval import ChromaRetriever


class FakeRetriever:
    def __init__(self, docs):
        self.docs, self.queries = docs, []

    def retrieve(self, query):
        self.queries.append(query)
        return self.docs


class FakeGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, question, context):
        self.calls.append((question, context))
        return "an answer"


DOC = Document(
    page_content="The keeper polished the lamp.",
    metadata={"book": "Book A", "chapter": "Chapter 4 - The Lamp", "page": 51},
)


class FakeStore:
    def as_retriever(self, **kwargs):
        self.kwargs = kwargs


@pytest.mark.parametrize(
    "search, expected",
    [("mmr", {"k": 20, "fetch_k": 80}), ("similarity", {"k": 20})],
)
def test_retriever_search_settings(search, expected):
    store = FakeStore()

    ChromaRetriever(store, top_k=20, search=search)

    assert store.kwargs == {"search_type": search, "search_kwargs": expected}


def test_graph_1_edges():
    graph = build_graph(FakeRetriever([]), FakeGenerator()).get_graph()

    assert {(e.source, e.target) for e in graph.edges} == {
        ("__start__", "retrieve"),
        ("retrieve", "generate"),
        ("generate", "__end__"),
    }


def test_graph_2_retrieve_called_once_and_fills_context():
    retriever = FakeRetriever([DOC])

    result = build_graph(retriever, FakeGenerator()).invoke({"question": "who?"})

    assert retriever.queries == ["who?"]
    assert result["context"] == [DOC]


def test_graph_3_generator_gets_question_and_context():
    generator = FakeGenerator()

    result = build_graph(FakeRetriever([DOC]), generator).invoke({"question": "who?"})

    assert generator.calls == [("who?", [DOC])]
    assert result["answer"] == "an answer"


def test_graph_3_context_format():
    assert format_context([DOC]) == "[Book A, ch. 4, p. 51]\nThe keeper polished the lamp."


def test_context_label_without_chapter_number():
    def label(chapter):
        doc = Document(page_content="x", metadata={"book": "B", "chapter": chapter, "page": 2})
        return format_context([doc]).splitlines()[0]

    assert label("Epilogue") == "[B, Epilogue, p. 2]"
    assert label("") == "[B, p. 2]"


def test_llm_generator_sends_system_prompt_and_context():
    model = FakeListChatModel(responses=["from the model"])
    generator = LlmAnswerGenerator(model, system_prompt="Use {only} the context.")

    messages = generator.build_messages("who?", [DOC])

    assert messages[0].content == "Use {only} the context."
    assert "[Book A, ch. 4, p. 51]" in messages[1].content
    assert "who?" in messages[1].content
    assert generator.generate("who?", [DOC]) == "from the model"


def test_graph_4_no_documents_skips_the_model():
    generator = FakeGenerator()

    result = build_graph(FakeRetriever([]), generator).invoke({"question": "who?"})

    assert result["answer"] == NOT_FOUND == "I couldn't find that in the books."
    assert generator.calls == []
