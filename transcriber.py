import whisper
import torch
from pathlib import Path
from typing import Optional

import logging
logger = logging.getLogger(__name__)

class Transcriber:
  def __init__(self, model_name: str = "large-v3-turbo", device: Optional[str] = None):
    self.model_name = model_name
    self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Initializing Transcriber with model: {model_name}")
    logger.info(f"Using device: {self.device}")

  @property
  def whisper_model(self):
    if not hasattr(self, '_whisper_model'):
      self._whisper_model = whisper.load_model(self.model_name, device=self.device)
    return self._whisper_model

  def transcribe_audio(self, audio_path: str, **kwargs):
      audio_path = Path(audio_path)
      
      if not audio_path.exists():
          raise FileNotFoundError(f"Audio file not found: {audio_path}")
      
      logger.info(f"Starting transcription of: {audio_path.name}")
      
      whisper_options = {
          "word_timestamps": True,
          "verbose": False,
          **kwargs
      }
      
      try:
          # Transcribe with Whisper
          logger.info("Running Whisper transcription...")
          result = self.whisper_model.transcribe(str(audio_path), **whisper_options)

          return result
          
      except Exception as e:
          logger.error(f"Transcription failed: {e}", exc_info=True)
          raise