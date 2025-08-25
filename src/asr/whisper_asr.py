"""
Whisper-based ASR implementation with multilingual support
"""

import whisper
import torch
import librosa
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import logging
from dataclasses import dataclass

from ..core.config import settings

logger = logging.getLogger(__name__)

@dataclass
class ASRResult:
    """ASR processing result"""
    text: str
    language: str
    confidence: float
    segments: List[Dict]
    processing_time: float

class WhisperASR:
    """Whisper-based ASR with multilingual support"""
    
    def __init__(self, model_size: str = "base"):
        """
        Initialize Whisper ASR
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
        """
        self.model_size = model_size
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.supported_languages = settings.SUPPORTED_LANGUAGES
        
        logger.info(f"Initializing Whisper ASR with model size: {model_size}")
        logger.info(f"Using device: {self.device}")
        
    def load_model(self) -> None:
        """Load the Whisper model"""
        try:
            self.model = whisper.load_model(self.model_size, device=self.device)
            logger.info(f"Whisper model {self.model_size} loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        """
        Preprocess audio file for ASR
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed audio array
        """
        try:
            # Load audio with librosa
            audio, sr = librosa.load(audio_path, sr=settings.SAMPLE_RATE)
            
            # Normalize audio
            audio = librosa.util.normalize(audio)
            
            # Remove silence
            audio, _ = librosa.effects.trim(audio, top_db=20)
            
            return audio
            
        except Exception as e:
            logger.error(f"Failed to preprocess audio {audio_path}: {e}")
            raise
    
    def detect_language(self, audio: np.ndarray) -> Tuple[str, float]:
        """
        Detect language from audio
        
        Args:
            audio: Audio array
            
        Returns:
            Tuple of (language_code, confidence)
        """
        if self.model is None:
            self.load_model()
        
        try:
            # Use Whisper's language detection
            audio_tensor = torch.from_numpy(audio).float().to(self.device)
            
            # Detect language
            _, probs = self.model.detect_language(audio_tensor)
            detected_lang = max(probs, key=probs.get)
            confidence = probs[detected_lang]
            
            return detected_lang, confidence
            
        except Exception as e:
            logger.error(f"Language detection failed: {e}")
            return "en", 0.5  # Fallback to English
    
    def transcribe_audio(
        self, 
        audio_path: str, 
        language: Optional[str] = None,
        task: str = "transcribe"
    ) -> ASRResult:
        """
        Transcribe audio to text
        
        Args:
            audio_path: Path to audio file
            language: Target language (auto-detect if None)
            task: transcribe or translate
            
        Returns:
            ASRResult object
        """
        if self.model is None:
            self.load_model()
        
        import time
        start_time = time.time()
        
        try:
            # Preprocess audio
            audio = self.preprocess_audio(audio_path)
            
            # Detect language if not provided
            if language is None:
                detected_lang, lang_confidence = self.detect_language(audio)
                logger.info(f"Detected language: {detected_lang} (confidence: {lang_confidence:.2f})")
            else:
                detected_lang = language
                lang_confidence = 1.0
            
            # Transcribe
            result = self.model.transcribe(
                audio,
                language=detected_lang if detected_lang in self.supported_languages else None,
                task=task,
                verbose=False
            )
            
            processing_time = time.time() - start_time
            
            # Extract segments with confidence scores
            segments = []
            for segment in result.get("segments", []):
                segments.append({
                    "start": segment.get("start", 0),
                    "end": segment.get("end", 0),
                    "text": segment.get("text", ""),
                    "confidence": segment.get("avg_logprob", 0)
                })
            
            # Calculate overall confidence
            overall_confidence = np.mean([seg.get("avg_logprob", 0) for seg in result.get("segments", [])])
            overall_confidence = max(0, min(1, (overall_confidence + 1) / 2))  # Normalize to 0-1
            
            asr_result = ASRResult(
                text=result["text"].strip(),
                language=detected_lang,
                confidence=overall_confidence,
                segments=segments,
                processing_time=processing_time
            )
            
            logger.info(f"ASR completed in {processing_time:.2f}s, confidence: {overall_confidence:.2f}")
            logger.debug(f"Transcribed text: {asr_result.text}")
            
            return asr_result
            
        except Exception as e:
            logger.error(f"ASR transcription failed: {e}")
            raise
    
    def transcribe_from_bytes(
        self, 
        audio_bytes: bytes, 
        language: Optional[str] = None
    ) -> ASRResult:
        """
        Transcribe audio from bytes
        
        Args:
            audio_bytes: Audio data as bytes
            language: Target language
            
        Returns:
            ASRResult object
        """
        # Save bytes to temporary file
        temp_path = settings.AUDIO_INPUT_DIR / "temp_audio.wav"
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(temp_path, "wb") as f:
            f.write(audio_bytes)
        
        try:
            result = self.transcribe_audio(str(temp_path), language)
            return result
        finally:
            # Clean up temporary file
            if temp_path.exists():
                temp_path.unlink()
    
    def get_supported_languages(self) -> List[str]:
        """Get list of supported languages"""
        return self.supported_languages.copy()
    
    def is_language_supported(self, language: str) -> bool:
        """Check if language is supported"""
        return language in self.supported_languages

# Global ASR instance
_asr_instance = None

def get_asr_instance() -> WhisperASR:
    """Get global ASR instance (singleton)"""
    global _asr_instance
    if _asr_instance is None:
        _asr_instance = WhisperASR(model_size=settings.DEFAULT_ASR_MODEL.split("-")[-1])
    return _asr_instance
