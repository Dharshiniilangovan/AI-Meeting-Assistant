import time
import numpy as np
from datasets import load_dataset
from evaluation.eval_pipeline import run_pipeline_evaluation
from graph.meeting_graph import meeting_app
from stt.whisper_transcriber import LocalTranscriber

def stream_one_full_meeting():
    dataset = load_dataset("edinburghcstr/ami", "ihm", split="train", streaming=True)
    
    audio_chunks = []
    ground_truth_texts = []
    target_meeting_id = None
    accumulated_duration = 0.0
    
    for sample in dataset:
        current_meeting_id = sample["meeting_id"]
        
        if target_meeting_id is None:
            target_meeting_id = current_meeting_id
            print(f"Locked onto Meeting ID: {target_meeting_id}")
            
        if current_meeting_id != target_meeting_id:
            break
            
        audio_array = sample["audio"]["array"]
        sample_rate = sample["audio"]["sampling_rate"]
        duration = len(audio_array) / sample_rate
        
        audio_chunks.append(audio_array)
        ground_truth_texts.append(sample["text"])
        accumulated_duration += duration
        
    print(f"Buffered {accumulated_duration / 60:.2f} minutes of audio.")
    
    combined_audio = np.concatenate(audio_chunks)

    combined_text = " ".join(ground_truth_texts) 
    
    return combined_audio, combined_text, target_meeting_id

def main():
    print(" AI MEETING ASSISTANT")


    audio_array, ground_truth, meeting_id = stream_one_full_meeting()

    transcriber = LocalTranscriber(model_size="base.en")
    
    start_time = time.time()
    transcript = transcriber.transcribe(audio_array)
    stt_time = time.time() - start_time
    
    print(f"Transcription complete in {stt_time:.2f} seconds.")
    initial_state = {
        "transcript": transcript,
        "transcript_chunks": [], 
        "action_items": [],
        "decisions": [],
        "current_summary": "",
        "validation_errors": []
    }
    graph_start = time.time()
    
    config = {"configurable": {"thread_id": meeting_id}}

    final_state = meeting_app.invoke(initial_state, config=config)
    
    graph_time = time.time() - graph_start

    print(f"MEETING {meeting_id}  ")
 
    final_report = final_state.get("current_summary", "No summary generated.")
    
    print(final_report)

    # Surface any system warnings
    errors = final_state.get("validation_errors", [])
    if errors:
        print("\nSYSTEM WARNINGS:")
        for e in errors:
            print(f"  - {e}")

    print(f"\n⏱Total STT Time: {stt_time:.2f}s")
    print(f"Total AI Agent Time: {graph_time:.2f}s")
    print(f"Total Pipeline Time: {stt_time + graph_time:.2f}s")
    
    golden_summary = """
    The team discussed processing a corpus of meeting data and creating a dictionary. 
    They decided to use the NITE XML framework (NXT) to handle utterances and word frequencies.
    Action items include calculating information density at the word level, storing data in 
    manageable chunks to keep RAM usage under 50MB, and building a frequency dictionary using a Java hash map.
    The team also agreed to treat individual meetings as topics to display synced data properly.
    """
    
    run_pipeline_evaluation(
        whisper_transcript=transcript,  
        true_transcript=ground_truth,  
        qwen_summary=final_report,      
        true_summary=golden_summary     
    )

if __name__ == "__main__":
    main()