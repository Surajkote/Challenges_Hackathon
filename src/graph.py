"""
graph.py — LangGraph StateGraph orchestration for the Reply Mirror Fraud Detection System.

Architecture:
  START
    └─→ data_gathering_node
          └─→ [PARALLEL] profiler_agent
                          geo_spatial_agent
                          communications_agent
                          financial_sequencer_agent
                └─→ chief_evaluator_agent
                      └─→ END
"""
from langgraph.graph import StateGraph, END, START
from src.state import FraudDetectionState
from src.agents import (
    data_gathering_node,
    profiler_agent,
    geo_spatial_agent,
    communications_agent,
    financial_sequencer_agent,
    chief_evaluator_agent,
)


def build_fraud_detection_graph() -> StateGraph:
    """
    Builds and compiles the LangGraph StateGraph for fraud detection.
    Returns a compiled graph ready for invocation.
    """
    graph = StateGraph(FraudDetectionState)

    # ── Nodes ─────────────────────────────────
    graph.add_node("data_gathering",   data_gathering_node)
    graph.add_node("profiler",         profiler_agent)
    graph.add_node("geo_spatial",      geo_spatial_agent)
    graph.add_node("communications",   communications_agent)
    graph.add_node("financial",        financial_sequencer_agent)
    graph.add_node("chief_evaluator",  chief_evaluator_agent)

    # ── Edges: START → Data Gathering ─────────
    graph.add_edge(START, "data_gathering")

    # ── Sequential chain (avoids rate-limiting free-tier models) ──
    # data_gathering → profiler → geo_spatial → communications → financial → chief_evaluator
    graph.add_edge("data_gathering",  "profiler")
    graph.add_edge("profiler",        "geo_spatial")
    graph.add_edge("geo_spatial",     "communications")
    graph.add_edge("communications",  "financial")
    graph.add_edge("financial",       "chief_evaluator")

    # ── Edges: Chief Evaluator → END ──────────
    graph.add_edge("chief_evaluator", END)

    return graph.compile()


# Module-level compiled graph (singleton for reuse)
_compiled_graph = None


def get_compiled_graph():
    """Return the compiled graph, building it once."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_fraud_detection_graph()
    return _compiled_graph
