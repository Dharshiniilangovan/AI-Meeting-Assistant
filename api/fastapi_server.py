from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
import uvicorn
from graph.meeting_graph import build_meeting_graph

app = FastAPI(title="AI Meeting Assistant API")
meeting_graph = build_meeting_graph()

class MeetingRequest(BaseModel):
    transcript: str

@app.post("/process-meeting")
async def process_meeting(request: MeetingRequest):
    if not request.transcript:
        raise HTTPException(status_code=400, detail="Transcript is required")

    # Initialize the graph state
    initial_state = {
        "transcript": request.transcript,
        "action_items": [],
        "decisions": [],
        "current_summary": "",
        "validation_errors": []
    }

    try:
        # Trigger the LangGraph DAG
        final_state = meeting_graph.invoke(initial_state)
        
        return {
            "status": "success",
            "summary": final_state.get("current_summary"),
            "action_items": final_state.get("action_items"),
            "decisions": final_state.get("decisions"),
            "errors": final_state.get("validation_errors")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)