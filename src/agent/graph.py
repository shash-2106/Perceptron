"""Compile the adaptive LangGraph campaign workflow."""
from __future__ import annotations
from langgraph.graph import StateGraph, START, END
from src.agent.nodes import create_nodes
from src.agent.state import CampaignState
from src.agent.tools import AgentServices


def build_campaign_graph(services: AgentServices, checkpointer=None):
    observe_node, decide_node, execute_node = create_nodes(services)
    workflow = StateGraph(CampaignState)
    workflow.add_node("observe", observe_node)
    workflow.add_node("decide", decide_node)
    workflow.add_node("execute", execute_node)
    workflow.add_edge(START, "observe")
    workflow.add_edge("observe", "decide")
    workflow.add_edge("decide", "execute")

    def route_after_execute(state: CampaignState):
        if state.get("status") in {"completed", "paused", "max_steps_reached"}:
            return END
        return "observe"

    workflow.add_conditional_edges("execute", route_after_execute)
    return workflow.compile(checkpointer=checkpointer)
