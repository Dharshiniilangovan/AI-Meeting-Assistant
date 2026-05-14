from langgraph.graph import StateGraph, START, END
import operator
from typing import Annotated, List, TypedDict

# --- LANGGRAPH STATE ---

class MeetingState(TypedDict):
    transcript: str 
    transcript_chunks: List[str] 
    
    action_items: Annotated[List[str], operator.add]
    decisions: Annotated[List[str], operator.add]
    
    current_summary: str 
    validation_errors: Annotated[List[str], operator.add]

# --- DUMMY AGENT NODES ---

def topic_agent(state: MeetingState):
    return {"transcript": state.get("transcript", "")}

def action_agent(state: MeetingState):
    return {"action_items": ["Task: Set up local LLM | Owner: User | Deadline: Next Week"]}

def decision_agent(state: MeetingState):
    return {"decisions": ["Decided to use local models exclusively."]}

def summary_agent(state: MeetingState):
    return {"current_summary": "Discussed the local-first architecture and graph routing."}

def synthesis_agent(state: MeetingState):
    return {}

# --- GRAPH CONSTRUCTION ---

def build_meeting_graph():
    builder = StateGraph(MeetingState)

    builder.add_node("topic", topic_agent)
    builder.add_node("actions", action_agent)
    builder.add_node("decisions", decision_agent)
    builder.add_node("summary", summary_agent)
    builder.add_node("synthesis", synthesis_agent)

    builder.add_edge(START, "topic")

    builder.add_edge("topic", "actions")
    builder.add_edge("topic", "decisions")
    builder.add_edge("topic", "summary")

    builder.add_edge("actions", "synthesis")
    builder.add_edge("decisions", "synthesis")
    builder.add_edge("summary", "synthesis")

    builder.add_edge("synthesis", END)

    return builder.compile()

# Expose the compiled graph
meeting_app = build_meeting_graph()