"""START -> retrieve -> generate -> END"""

from langgraph.graph import END, START, StateGraph

from askharry.chat.state import RAGState
from askharry.core.protocols import AnswerGenerator, Retriever

NOT_FOUND = "I couldn't find that in the books."


def build_graph(retriever: Retriever, generator: AnswerGenerator):
    def retrieve(state: RAGState) -> dict:
        return {"context": retriever.retrieve(state["question"])}

    def generate(state: RAGState) -> dict:
        if not state["context"]:
            return {"answer": NOT_FOUND}
        return {"answer": generator.generate(state["question"], state["context"])}

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
