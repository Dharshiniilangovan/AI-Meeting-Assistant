from faster_whisper import WhisperModel
import os
import numpy as np
from typing import Union

class LocalTranscriber:
    def __init__(self, model_size="base.en"):
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, audio_input: Union[str, np.ndarray]) -> str:
        if isinstance(audio_input, str) and not os.path.exists(audio_input):
            raise FileNotFoundError(f"Audio file not found: {audio_input}")
        segments, info = self.model.transcribe(audio_input, beam_size=5)
        
        transcript = []
        for segment in segments:
            transcript.append(segment.text)
            
        return " ".join(transcript).strip()
