from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from graph.meeting_graph import MeetingState

def summary_agent(state: MeetingState):
    transcript = state.get("transcript", "")
    
    llm = ChatOllama(model="qwen:7b", temperature=0.1)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Write a concise, professional executive summary of the following meeting transcript. "
                   "Capture the main topics discussed and the overall outcome in a single paragraph."),
        ("human", "Transcript:\n{transcript}")
    ])
    
    chain = prompt | llm | StrOutputParser()
    
    try:
        result = chain.invoke({"transcript": transcript})
        return {"current_summary": result}
    except Exception as e:
        return {"validation_errors": [f"Summary Agent Error: {str(e)}"]}