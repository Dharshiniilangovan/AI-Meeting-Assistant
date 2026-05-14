from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from graph.meeting_graph import MeetingState

def decision_agent(state: MeetingState):
    transcript = state.get("transcript", "")
    
    llm = ChatOllama(model="qwen:7b", temperature=0)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a precise meeting analyzer. Extract key decisions made during the meeting. "
                   "Focus strictly on final agreements or approved directions. "
                   "Format them as a simple bulleted list. If no decisions are found, state 'No decisions recorded.'"),
        ("human", "Transcript:\n{transcript}")
    ])
    
    chain = prompt | llm | StrOutputParser()
    
    try:
        result = chain.invoke({"transcript": transcript})
        return {"decisions": [result]}
    except Exception as e:
        return {"validation_errors": [f"Decision Agent Error: {str(e)}"]}