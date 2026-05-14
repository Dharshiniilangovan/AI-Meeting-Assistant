from langchain_text_splitters import RecursiveCharacterTextSplitter
from schemas.output_schema import MeetingState

def topic_agent(state: MeetingState):
    transcript = state.get("transcript", "")
    
    if not transcript:
        return {"validation_errors": ["Topic Agent Error: Empty transcript."]}

    # A 7B model comfortably handles ~8k tokens. 
    # 1 token is roughly 4 characters. We use 15,000 characters to be safe.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=8000,
        chunk_overlap=800, 
        length_function=len,
    )

    chunks = text_splitter.split_text(transcript)
    
    return {"transcript_chunks": chunks}