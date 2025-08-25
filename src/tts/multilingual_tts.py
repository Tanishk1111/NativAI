"""
Multilingual TTS with prosody optimization
"""

import asyncio
import logging
import os
import io
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
import time

# TTS engines
import edge_tts
from gtts import gTTS
import pydub
from pydub import AudioSegment
from pydub.effects import normalize, speedup

from ..core.config import settings

logger = logging.getLogger(__name__)

@dataclass
class TTSResult:
    """TTS processing result"""
    audio_path: str
    audio_bytes: bytes
    language: str
    voice: str
    prosody_applied: Dict[str, Any]
    processing_time: float
    duration: float

class MultilingualTTS:
    """Multilingual TTS with prosody optimization"""
    
    def __init__(self):
        """Initialize TTS system"""
        self.edge_voices = {}
        self.language_voice_map = {
            "en": "en-US-JennyNeural",
            "es": "es-ES-ElviraNeural", 
            "fr": "fr-FR-DeniseNeural",
            "de": "de-DE-KatjaNeural",
            "it": "it-IT-ElsaNeural",
            "pt": "pt-BR-FranciscaNeural",
            "ru": "ru-RU-SvetlanaNeural",
            "zh": "zh-CN-XiaoxiaoNeural",
            "ja": "ja-JP-NanamiNeural",
            "ko": "ko-KR-SunHiNeural",
            "hi": "hi-IN-SwaraNeural",
            "ar": "ar-SA-ZariyahNeural"
        }
        
        self.prosody_settings = {
            "speed": {"slow": "-20%", "normal": "+0%", "fast": "+20%"},
            "pitch": {"low": "-10%", "normal": "+0%", "high": "+10%"},
            "volume": {"quiet": "-20%", "normal": "+0%", "loud": "+20%"}
        }
        
        logger.info("Multilingual TTS initialized")
    
    async def synthesize_text(
        self,
        text: str,
        language: str = "en",
        voice: Optional[str] = None,
        prosody_hints: Optional[Dict[str, Any]] = None,
        output_format: str = "mp3"
    ) -> TTSResult:
        """
        Synthesize text to speech
        
        Args:
            text: Text to synthesize
            language: Language code
            voice: Specific voice to use
            prosody_hints: Prosody optimization hints
            output_format: Output audio format
            
        Returns:
            TTSResult object
        """
        start_time = time.time()
        
        try:
            # Validate language
            if language not in settings.SUPPORTED_LANGUAGES:
                logger.warning(f"Language {language} not supported, falling back to English")
                language = "en"
            
            # Select voice
            selected_voice = voice or self.language_voice_map.get(language, "en-US-JennyNeural")
            
            # Apply prosody optimization
            optimized_text = self._apply_prosody_optimization(text, prosody_hints or {})
            
            # Generate audio using Edge TTS (preferred for quality)
            audio_bytes = await self._generate_with_edge_tts(
                optimized_text, selected_voice, prosody_hints or {}
            )
            
            # Post-process audio
            audio_bytes = self._post_process_audio(audio_bytes, prosody_hints or {})
            
            # Save to file
            timestamp = int(time.time() * 1000)
            output_filename = f"tts_output_{timestamp}.{output_format}"
            output_path = settings.AUDIO_OUTPUT_DIR / output_filename
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, "wb") as f:
                f.write(audio_bytes)
            
            # Calculate duration
            audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes))
            duration = len(audio_segment) / 1000.0  # Convert to seconds
            
            processing_time = time.time() - start_time
            
            result = TTSResult(
                audio_path=str(output_path),
                audio_bytes=audio_bytes,
                language=language,
                voice=selected_voice,
                prosody_applied=prosody_hints or {},
                processing_time=processing_time,
                duration=duration
            )
            
            logger.info(f"TTS completed in {processing_time:.2f}s, duration: {duration:.2f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"TTS synthesis failed: {e}")
            # Fallback to gTTS
            return await self._fallback_gtts(text, language)
    
    async def _generate_with_edge_tts(
        self, 
        text: str, 
        voice: str, 
        prosody_hints: Dict[str, Any]
    ) -> bytes:
        """Generate audio using Edge TTS"""
        try:
            # Create SSML with prosody
            ssml_text = self._create_ssml(text, voice, prosody_hints)
            
            # Generate audio
            communicate = edge_tts.Communicate(ssml_text, voice)
            audio_bytes = b""
            
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_bytes += chunk["data"]
            
            return audio_bytes
            
        except Exception as e:
            logger.error(f"Edge TTS failed: {e}")
            raise
    
    def _create_ssml(self, text: str, voice: str, prosody_hints: Dict[str, Any]) -> str:
        """Create SSML with prosody controls"""
        # Extract prosody settings
        rate = prosody_hints.get("speed", "normal")
        pitch = prosody_hints.get("pitch", "normal")
        volume = prosody_hints.get("volume", "normal")
        
        # Map to SSML values
        rate_value = self.prosody_settings["speed"].get(rate, "+0%")
        pitch_value = self.prosody_settings["pitch"].get(pitch, "+0%")
        volume_value = self.prosody_settings["volume"].get(volume, "+0%")
        
        # Handle emphasis and pauses
        processed_text = self._process_text_for_ssml(text, prosody_hints)
        
        ssml = f"""
        <speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">
            <voice name="{voice}">
                <prosody rate="{rate_value}" pitch="{pitch_value}" volume="{volume_value}">
                    {processed_text}
                </prosody>
            </voice>
        </speak>
        """.strip()
        
        return ssml
    
    def _process_text_for_ssml(self, text: str, prosody_hints: Dict[str, Any]) -> str:
        """Process text for SSML with emphasis and pauses"""
        processed = text
        
        # Add emphasis
        emphasis_points = prosody_hints.get("emphasis", [])
        for point in emphasis_points:
            if isinstance(point, int) and point < len(text):
                # Find word containing the emphasis point
                words = text.split()
                current_pos = 0
                for i, word in enumerate(words):
                    if current_pos <= point <= current_pos + len(word):
                        words[i] = f'<emphasis level="strong">{word}</emphasis>'
                        break
                    current_pos += len(word) + 1
                processed = " ".join(words)
        
        # Add pauses
        pauses = prosody_hints.get("pauses", [])
        for pause in pauses:
            if isinstance(pause, dict) and "position" in pause:
                position = pause["position"]
                duration = pause.get("duration", 0.5)
                if position < len(processed):
                    pause_tag = f'<break time="{duration}s"/>'
                    processed = processed[:position] + pause_tag + processed[position:]
        
        return processed
    
    def _apply_prosody_optimization(self, text: str, prosody_hints: Dict[str, Any]) -> str:
        """Apply text-level prosody optimizations"""
        optimized = text
        
        # Add natural pauses at punctuation
        optimized = optimized.replace(", ", ", ")
        optimized = optimized.replace(". ", ". ")
        optimized = optimized.replace("? ", "? ")
        optimized = optimized.replace("! ", "! ")
        
        # Expand contractions for better pronunciation
        contractions = {
            "can't": "cannot",
            "won't": "will not", 
            "shouldn't": "should not",
            "wouldn't": "would not",
            "couldn't": "could not",
            "mustn't": "must not",
            "needn't": "need not"
        }
        
        for contraction, expansion in contractions.items():
            optimized = optimized.replace(contraction, expansion)
            optimized = optimized.replace(contraction.title(), expansion.title())
        
        return optimized
    
    def _post_process_audio(self, audio_bytes: bytes, prosody_hints: Dict[str, Any]) -> bytes:
        """Post-process audio with effects"""
        try:
            # Load audio
            audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
            
            # Apply speed adjustment
            speed = prosody_hints.get("speed", "normal")
            if speed == "fast":
                audio = speedup(audio, playback_speed=1.2)
            elif speed == "slow":
                audio = speedup(audio, playback_speed=0.8)
            
            # Normalize volume
            audio = normalize(audio)
            
            # Apply volume adjustment
            volume = prosody_hints.get("volume", "normal")
            if volume == "loud":
                audio = audio + 5  # Increase by 5dB
            elif volume == "quiet":
                audio = audio - 5  # Decrease by 5dB
            
            # Export back to bytes
            output_buffer = io.BytesIO()
            audio.export(output_buffer, format="mp3")
            return output_buffer.getvalue()
            
        except Exception as e:
            logger.error(f"Audio post-processing failed: {e}")
            return audio_bytes  # Return original if processing fails
    
    async def _fallback_gtts(self, text: str, language: str) -> TTSResult:
        """Fallback to gTTS if Edge TTS fails"""
        start_time = time.time()
        
        try:
            logger.info("Using gTTS fallback")
            
            # Map language codes for gTTS
            gtts_lang = language if language in ["en", "es", "fr", "de", "it", "pt", "ru", "zh", "ja", "ko", "hi", "ar"] else "en"
            
            # Generate audio
            tts = gTTS(text=text, lang=gtts_lang, slow=False)
            
            # Save to bytes
            audio_buffer = io.BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_bytes = audio_buffer.getvalue()
            
            # Save to file
            timestamp = int(time.time() * 1000)
            output_filename = f"tts_fallback_{timestamp}.mp3"
            output_path = settings.AUDIO_OUTPUT_DIR / output_filename
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, "wb") as f:
                f.write(audio_bytes)
            
            processing_time = time.time() - start_time
            
            # Calculate duration
            audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes))
            duration = len(audio_segment) / 1000.0
            
            return TTSResult(
                audio_path=str(output_path),
                audio_bytes=audio_bytes,
                language=gtts_lang,
                voice="gTTS",
                prosody_applied={},
                processing_time=processing_time,
                duration=duration
            )
            
        except Exception as e:
            logger.error(f"gTTS fallback failed: {e}")
            raise
    
    def get_available_voices(self, language: str = None) -> List[Dict[str, str]]:
        """Get available voices for language"""
        if language:
            return [{"voice": self.language_voice_map.get(language, "en-US-JennyNeural"), "language": language}]
        else:
            return [{"voice": voice, "language": lang} for lang, voice in self.language_voice_map.items()]
    
    def get_supported_languages(self) -> List[str]:
        """Get supported languages"""
        return list(self.language_voice_map.keys())
    
    async def get_voice_list(self) -> List[Dict[str, Any]]:
        """Get full list of Edge TTS voices"""
        try:
            voices = await edge_tts.list_voices()
            return [
                {
                    "name": voice["Name"],
                    "language": voice["Locale"],
                    "gender": voice["Gender"],
                    "description": voice["FriendlyName"]
                }
                for voice in voices
            ]
        except Exception as e:
            logger.error(f"Failed to get voice list: {e}")
            return []

# Global TTS instance
_tts_instance = None

def get_tts_instance() -> MultilingualTTS:
    """Get global TTS instance (singleton)"""
    global _tts_instance
    if _tts_instance is None:
        _tts_instance = MultilingualTTS()
    return _tts_instance
