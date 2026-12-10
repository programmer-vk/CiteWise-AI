"""
            +-> guard ---+
START ------+            +-> gate -> refuse -> END                      (off-topic / unsafe / too long)
            +-> analyze -+       -> cache_lookup -> (summarize) -> END     (same question answered before)
                                 -> [cache_lookup ->] retrieve -> grade -> generate -> (summarize) -> END
                                       ^          |  \
                                       +- rewrite +   web_search -> generate   (nothing relevant after retries)
                                 -> web_search -> generate                      (route "web")
                                 -> generate                                    (route "conversation")

guard and analyze run in parallel, so the input guardrail adds no latency.
"""

from langgraph.graph import END, START, StateGraph

from src.chat.nodes import ChatNodes
from src.chat.state import ChatState


def build_graph(nodes: ChatNodes, checkpointer=None):
    graph = StateGraph(ChatState)
    graph.add_node("guard", nodes.guard)
    graph.add_node("analyze", nodes.analyze)
    graph.add_node("gate", nodes.gate)
    graph.add_node("refuse", nodes.refuse)
    graph.add_node("cache_lookup", nodes.cache_lookup)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade", nodes.grade)
    graph.add_node("rewrite", nodes.rewrite)
    graph.add_node("web_search", nodes.web_search)
    graph.add_node("generate", nodes.generate)
    graph.add_node("summarize", nodes.summarize)

    graph.add_edge(START, "guard")
    graph.add_edge(START, "analyze")
    graph.add_edge(["guard", "analyze"], "gate")
    graph.add_conditional_edges("gate", nodes.after_gate, ["refuse", "cache_lookup", "retrieve", "web_search", "generate"])
    graph.add_conditional_edges("cache_lookup", nodes.after_cache,
                                {"retrieve": "retrieve", "summarize": "summarize", "end": END})
    graph.add_edge("refuse", END)
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", nodes.after_grade, ["generate", "rewrite", "web_search"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("web_search", "generate")
    graph.add_conditional_edges("generate", nodes.after_generate, {"summarize": "summarize", "end": END})
    graph.add_edge("summarize", END)
    return graph.compile(checkpointer=checkpointer)
