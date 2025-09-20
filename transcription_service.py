"""
Transcription Service Module

This module provides transcription functionality using OpenAI's Whisper large-v3-turbo model
with word-level timestamps and spaCy-based sentence chunking for English learning applications.
"""

import json
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path
import time
from spliter import Spliter, SentenceChunk
from transcriber import Transcriber

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TranscriptionResult:
    """Complete transcription result with metadata."""
    transcribe_result: Dict
    language: str
    sentences: List[SentenceChunk]
    total_duration: float
    processing_time: float
    model_used: str
    audio_file: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "transcribe_result": self.transcribe_result,
            "language": self.language,
            "sentences": [sentence.to_dict() for sentence in self.sentences],
            "total_duration": self.total_duration,
            "processing_time": self.processing_time,
            "model_used": self.model_used,
            "audio_file": self.audio_file,
            "metadata": {
                "sentence_count": len(self.sentences),
                "total_words": sum(sentence.word_count for sentence in self.sentences),
                "average_sentence_length": round(sum(sentence.word_count for sentence in self.sentences) / len(self.sentences), 1) if self.sentences else 0,
                "average_sentence_duration": round(sum(sentence.end - sentence.start for sentence in self.sentences) / len(self.sentences), 2) if self.sentences else 0
            }
        }

class TranscriptionService:
    """Main transcription service class."""
    
    def __init__(self):
        self._load_transcriber()
        self._load_spliter()

    def _load_spliter(self):
        """Load the spliter model."""
        self.spliter = Spliter()

    def _load_transcriber(self):
        """Load the transcriber model."""
        self.transcriber = Transcriber()
    
    def transcribe_audio(self, audio_path: str, use_spacy: bool = True, **kwargs) -> TranscriptionResult:
        start_time = time.time()
        
        try:
            result = self.transcriber.transcribe_audio(audio_path, **kwargs)
            semantic_chunks = self.spliter.create_semantic_chunks(result, use_spacy=use_spacy)
            
            processing_time = time.time() - start_time
            
            transcription_result = TranscriptionResult(
                transcribe_result=result,
                language=result["language"],
                sentences=semantic_chunks,
                total_duration=result.get("segments", [{}])[-1].get("end", 0) if result.get("segments") else 0,
                processing_time=round(processing_time, 2),
                model_used=self.transcriber.model_name,
                audio_file=audio_path
            )
            
            logger.info(f"✓ Transcription completed in {processing_time:.2f}s")
            logger.info(f"  - Language: {result['language']}")
            logger.info(f"  - Sentences: {len(semantic_chunks)}")
            logger.info(f"  - Total words: {sum(chunk.word_count for chunk in semantic_chunks)}")
            
            return transcription_result
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}", exc_info=True)
            raise

    def save_transcription(self, result: TranscriptionResult, output_path: str, format: str = "json"):
        """
        Save transcription result to file.
        
        Args:
            result: TranscriptionResult object
            output_path: Output file path
            format: Output format ("json", "txt", "srt")
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format.lower() == "json":
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
        
        elif format.lower() == "txt":
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(f"Transcription of: {result.audio_file}\n")
                f.write(f"Language: {result.language}\n")
                f.write(f"Duration: {result.total_duration:.2f}s\n")
                f.write(f"Processing time: {result.processing_time:.2f}s\n")
                f.write("=" * 50 + "\n\n")
                
                for i, sentence in enumerate(result.sentences, 1):
                    f.write(f"[{sentence.start:.2f}s - {sentence.end:.2f}s] ")
                    f.write(f"Sentence {i}: {sentence.text}\n")
                    
                    # Write word-level timestamps
                    for word in sentence.words:
                        f.write(f"  {word.word} [{word.start:.2f}s-{word.end:.2f}s]")
                        if word.confidence:
                            f.write(f" (conf: {word.confidence:.2f})")
                        f.write("\n")
                    f.write("\n")
        
        elif format.lower() == "srt":
            with open(output_path, "w", encoding="utf-8") as f:
                for i, sentence in enumerate(result.sentences, 1):
                    start_time = self._seconds_to_srt_time(sentence.start)
                    end_time = self._seconds_to_srt_time(sentence.end)
                    
                    f.write(f"{i}\n")
                    f.write(f"{start_time} --> {end_time}\n")
                    f.write(f"{sentence.text}\n\n")
        
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"✓ Transcription saved to: {output_path}")
    
    def _seconds_to_srt_time(self, seconds: float) -> str:
        """Convert seconds to SRT time format."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millisecs = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millisecs:03d}"

# Convenience function for quick transcription
def transcribe_file(audio_path: str, output_dir: str = "output", **kwargs) -> TranscriptionResult:
    """
    Quick transcription function.
    
    Args:
        audio_path: Path to audio file
        output_dir: Directory to save results
        **kwargs: Additional arguments for transcription
    
    Returns:
        TranscriptionResult object
    """
    service = TranscriptionService()
    result = service.transcribe_audio(audio_path, **kwargs)
    
    # Save in multiple formats
    output_path = Path(output_dir)
    audio_name = Path(audio_path).stem
    
    service.save_transcription(result, output_path / f"{audio_name}.json", "json")
    service.save_transcription(result, output_path / f"{audio_name}.txt", "txt")
    service.save_transcription(result, output_path / f"{audio_name}.srt", "srt")
    
    return result
