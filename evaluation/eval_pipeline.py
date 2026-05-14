import jiwer
from rouge_score import rouge_scorer
from bert_score import score as calc_bert_score

def run_pipeline_evaluation(whisper_transcript: str, true_transcript: str, qwen_summary: str, true_summary: str):
    print(" AI PIPELINE EVALUATION METRICS")

    # 1. Evaluate Speech-to-Text (Faster-Whisper)
    print("\nSPEECH-TO-TEXT METRICS:")
    try:
        # Standardize text for a fair comparison
        truth_clean = " ".join(true_transcript.lower().split())
        whisper_clean = " ".join(whisper_transcript.lower().split())
        
        wer_score = jiwer.wer(truth_clean, whisper_clean)
        cer_score = jiwer.cer(truth_clean, whisper_clean)
        
        print(f"Word Error Rate (WER):      {wer_score * 100:.2f}%")
        print(f"Character Error Rate (CER): {cer_score * 100:.2f}%")
        
        if wer_score < 0.15:
            print("Status: EXCELLENT (Whisper nailed the transcription)")
        else:
            print("Status: NEEDS IMPROVEMENT (Whisper struggled with accents or audio quality)")
            
    except Exception as e:
        print(f"Could not calculate STT metrics: {e}")

    # 2. Evaluate Summarization (Qwen)
    print("\nSUMMARIZATION METRICS (ROUGE):")
    try:
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(true_summary, qwen_summary)
        
        print(f"ROUGE-1 (Single Words):  {scores['rouge1'].fmeasure * 100:.2f}% overlap")
        print(f"ROUGE-2 (Word Pairs):    {scores['rouge2'].fmeasure * 100:.2f}% overlap")
        print(f"ROUGE-L (Sentence Flow): {scores['rougeL'].fmeasure * 100:.2f}% overlap")
    except Exception as e:
        print(f"Could not calculate ROUGE: {e}")

    # 3. Evaluate Semantic Meaning (BERTScore)
    print("\nSEMANTIC MEANING (BERTScore):")
    try:
        # P = Precision, R = Recall, F1 = Balanced Score
        P, R, F1 = calc_bert_score([qwen_summary], [true_summary], lang="en", verbose=False)
        
        print(f"Semantic Precision: {P.item() * 100:.2f}%")
        print(f"Semantic Recall:    {R.item() * 100:.2f}%")
        print(f"Semantic F1-Score:  {F1.item() * 100:.2f}%")
        
        if F1.item() > 0.85:
            print("Status: EXCELLENT (Qwen captured the exact meaning of the meeting!)")
        elif F1.item() > 0.70:
            print("Status: GOOD (Qwen got the main points across)")
        else:
            print("Status: POOR (Qwen hallucinated or missed the core meaning)")
            
    except Exception as e:
        print(f"Could not calculate BERTScore: {e}")
    