from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Import your state schema
from schemas.output_schema import MeetingState

def synthesis_agent(state: MeetingState):    
    # Grab the parallel outputs
    raw_actions = "\n".join(state.get("action_items", []))
    raw_decisions = "\n".join(state.get("decisions", []))
    
    # Point to your local Qwen model
    llm = ChatOllama(model="qwen:7b", temperature=0)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a strict AI editor. Review the following extracted meeting data. "
                   "Remove any duplicate action items or redundant decisions. "
                   "Format the final output as a clean, professional Markdown report. "
                   "CRITICAL RULE: DO NOT add any external suggestions, advice, or commentary. "
                   "Only output the extracted facts."),
        ("human", "Raw Actions:\n{actions}\n\nRaw Decisions:\n{decisions}")
    ])
    
    chain = prompt | llm | StrOutputParser()
    
    try:
        final_report = chain.invoke({
            "actions": raw_actions, 
            "decisions": raw_decisions
        })
        # Overwrite the summary with the finalized markdown report
        return {"current_summary": final_report}
    except Exception as e:
        return {"validation_errors": [f"Synthesis Error: {str(e)}"]}