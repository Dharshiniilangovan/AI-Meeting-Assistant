import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END
from schemas.output_schema import MeetingState

# Import all your real AI agents
from agents.topic_agent import topic_agent
from agents.action_agent import action_agent
from agents.decision_agent import decision_agent
from agents.summary_agent import summary_agent
from agents.synthesis_agent import synthesis_agent

def build_meeting_graph():
    builder = StateGraph(MeetingState)

    # Registering our AI agent functions
    builder.add_node("topic", topic_agent)
    builder.add_node("actions", action_agent)
    builder.add_node("decisions", decision_agent)
    builder.add_node("summary", summary_agent)
    builder.add_node("synthesis", synthesis_agent)

    builder.add_edge(START, "topic")

    # Parallel branching
    builder.add_edge("topic", "actions")
    builder.add_edge("topic", "decisions")
    builder.add_edge("topic", "summary")

    # Merge back to synthesis
    builder.add_edge("actions", "synthesis")
    builder.add_edge("decisions", "synthesis")
    builder.add_edge("summary", "synthesis")

    builder.add_edge("synthesis", END)
 
    conn = sqlite3.connect("meeting_memory.sqlite", check_same_thread=False)
    memory = SqliteSaver(conn)

    # Compile the graph WITH the memory attached
    return builder.compile(checkpointer=memory)

# Expose the compiled graph
meeting_app = build_meeting_graph()