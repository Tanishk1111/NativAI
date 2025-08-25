"""
Configuration settings for NativAI Platform
"""

import os
from pathlib import Path
from typing import List, Optional
from pydantic import BaseSettings

class Settings(BaseSettings):
    """Application settings"""
    
    # Server settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True
    
    # API settings
    API_VERSION: str = "v1"
    SECRET_KEY: str = "your-secret-key-change-in-production"
    
    # Model settings
    DEFAULT_ASR_MODEL: str = "whisper-base"
    DEFAULT_LLM_MODEL: str = "microsoft/DialoGPT-medium"
    DEFAULT_TTS_LANGUAGE: str = "en"
    
    # Supported languages
    SUPPORTED_LANGUAGES: List[str] = [
        "en", "es", "fr", "de", "it", "pt", "ru", "zh", "ja", "ko", "hi", "ar"
    ]
    
    # Audio settings
    SAMPLE_RATE: int = 16000
    AUDIO_FORMAT: str = "wav"
    MAX_AUDIO_DURATION: int = 60  # seconds
    
    # File paths
    BASE_DIR: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = DATA_DIR / "models"
    AUDIO_INPUT_DIR: Path = DATA_DIR / "audio" / "input"
    AUDIO_OUTPUT_DIR: Path = DATA_DIR / "audio" / "output"
    CONVERSATIONS_DIR: Path = DATA_DIR / "conversations"
    
    # LangChain/LangGraph settings
    LANGCHAIN_TRACING_V2: bool = True
    LANGCHAIN_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    
    # Guardrails settings
    MAX_RESPONSE_LENGTH: int = 500
    TOXICITY_THRESHOLD: float = 0.7
    ENABLE_CONTENT_FILTER: bool = True
    
    # Performance settings
    MAX_CONCURRENT_REQUESTS: int = 10
    REQUEST_TIMEOUT: int = 30
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Create global settings instance
settings = Settings()
