"""
graph/langgraph_flow.py
========================
LangGraph workflow orchestration for QA_Agent.

GRAPH STRUCTURE:
  START → router_node → rag_node   → generation_node → END
                      ↘ data_node  ↗

Each node in the graph is a function that receives and returns a State dict.
LangGraph routes between nodes based on the value set by the router.

STATE SCHEMA:
  {
    "query":  str   — the original user question
    "route":  str   — "rag" or "data" (set by router_node)
    "answer": str   — the final answer (set by generation_node)
  }
"""

from typing import TypedDict, Literal

from langgraph.graph import StateGraph, START, END

from agents.router import route_query, ROUTE_RAG, ROUTE_DATA, ROUTE_CHITCHAT
from agents.rag_agent import run_rag_agent
from agents.sql_agent import run_sql_agent
from utils.logger import get_logger

logger = get_logger(__name__)


# ── State definition ──────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """The shared state object that flows through the LangGraph nodes."""
    query: str    # Original user question
    route: str    # Set by router node: "rag" or "data"
    answer: str   # Set by generation nodes


# ── Node functions ────────────────────────────────────────────────────────────

def router_node(state: AgentState) -> AgentState:
    """
    Node 1: Classify the user query.

    Calls Gemini to determine whether this is a document question
    or a data analysis question, then stores the route in state.
    """
    query = state["query"]
    logger.info(f"[Graph] router_node: classifying query...")
    route = route_query(query)
    return {**state, "route": route}


def rag_node(state: AgentState) -> AgentState:
    """
    Node 2a: RAG pipeline for document questions.

    Retrieves relevant chunks from pgvector and generates a grounded answer.
    """
    logger.info("[Graph] rag_node: running RAG agent...")
    answer = run_rag_agent(state["query"])
    return {**state, "answer": answer}


def data_node(state: AgentState) -> AgentState:
    """
    Node 2b: SQL pipeline for data analysis questions.

    Generates and executes a SQL query, then synthesises a plain-English answer.
    """
    logger.info("[Graph] data_node: running SQL agent...")
    answer = run_sql_agent(state["query"])
    return {**state, "answer": answer}


def chitchat_node(state: AgentState) -> AgentState:
    """
    Node 2c: Chit-Chat pipeline for simple greetings.
    """
    logger.info("[Graph] chitchat_node: immediate response...")
    answer = "Hello! I am your QA AI Agent. Ask me a question about your documents or data!"
    return {**state, "answer": answer}


# ── Conditional edge: Router → (RAG or DATA) ─────────────────────────────────

def route_decision(state: AgentState) -> Literal["rag_node", "data_node", "chitchat_node"]:
    """
    Conditional edge function: determines which node to visit after routing.

    LangGraph calls this after router_node to decide the next node.
    """
    route = state.get("route", ROUTE_RAG)
    if route == ROUTE_DATA:
        logger.info("[Graph] Branching → data_node")
        return "data_node"
    elif route == ROUTE_CHITCHAT:
        logger.info("[Graph] Branching → chitchat_node")
        return "chitchat_node"
    else:
        logger.info("[Graph] Branching → rag_node")
        return "rag_node"


# ── Build the graph ───────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Assemble and compile the LangGraph workflow.

    Graph topology:
      START → router_node → [rag_node | data_node] → END

    Returns:
        A compiled LangGraph application (callable).
    """
    graph = StateGraph(AgentState)

    # Register all nodes
    graph.add_node("router_node", router_node)
    graph.add_node("rag_node",    rag_node)
    graph.add_node("data_node",   data_node)
    graph.add_node("chitchat_node", chitchat_node)

    # Entry point
    graph.add_edge(START, "router_node")

    # Conditional branching from router → rag or data
    graph.add_conditional_edges(
        "router_node",
        route_decision,
        {
            "rag_node":  "rag_node",
            "data_node": "data_node",
            "chitchat_node": "chitchat_node",
        },
    )

    # Both agent nodes go directly to END
    graph.add_edge("rag_node",  END)
    graph.add_edge("data_node", END)
    graph.add_edge("chitchat_node", END)

    logger.info("[Graph] LangGraph workflow compiled.")
    return graph.compile()


# ── Public API ────────────────────────────────────────────────────────────────

# Lazy-initialised graph instance (built once on first use)
_graph = None


def run_pipeline(query: str) -> str:
    """
    Run the full QA pipeline for a given query.

    This is the main entry point called by main.py.

    Args:
        query: The user's natural language question.

    Returns:
        The final answer string.
    """
    global _graph
    if _graph is None:
        _graph = build_graph()

    initial_state: AgentState = {
        "query":  query,
        "route":  "",
        "answer": "",
    }

    logger.info(f"[Graph] Starting pipeline for: '{query[:80]}'")
    result = _graph.invoke(initial_state)
    return result.get("answer", "No answer was generated.")
