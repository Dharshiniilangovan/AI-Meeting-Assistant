from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from schemas.output_schema import MeetingState

def action_agent(state: MeetingState):
    print("[Node] -> Extracting Action Items...")
    chunks = state.get("transcript_chunks", []) 
    
    llm = ChatOllama(model="qwen:7b", temperature=0)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract all action items from this transcript segment. "
                   "Format as a bulleted list. If none, state 'No action items recorded.'"),
        ("human", "Transcript Segment:\n{transcript}")
    ])
    
    chain = prompt | llm | StrOutputParser()
    
    try:
        results = chain.batch([{"transcript": chunk} for chunk in chunks])
        return {"action_items": results} 
    except Exception as e:
        return {"validation_errors": [f"Action Agent Error: {str(e)}"]}