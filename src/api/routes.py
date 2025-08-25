"""
API routes for NativAI Platform
"""

import asyncio
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
import json
import tempfile

from fastapi import APIRouter, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from ..asr.whisper_asr import get_asr_instance
from ..llm.conversation_agent import get_agent_instance
from ..tts.multilingual_tts import get_tts_instance
from ..core.config import settings

logger = logging.getLogger(__name__)

# API Models
class TextInput(BaseModel):
    text: str
    language: Optional[str] = "en"
    context: Optional[Dict[str, Any]] = {}

class VoiceAgentConfig(BaseModel):
    name: str
    description: str
    language: str
    voice: Optional[str] = None
    personality: Optional[str] = "helpful"
    system_prompt: Optional[str] = None

class ConversationRequest(BaseModel):
    message: str
    language: Optional[str] = "en"
    agent_id: Optional[str] = "default"

# Router
router = APIRouter()

# Global instances
asr_instance = None
agent_instance = None
tts_instance = None

@router.on_event("startup")
async def startup():
    """Initialize components"""
    global asr_instance, agent_instance, tts_instance
    logger.info("Initializing API components...")
    
    asr_instance = get_asr_instance()
    agent_instance = get_agent_instance()
    tts_instance = get_tts_instance()

@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "version": "1.0.0"}

@router.get("/supported-languages")
async def get_supported_languages():
    """Get supported languages"""
    return {"languages": settings.SUPPORTED_LANGUAGES}

# ASR Endpoints
@router.post("/asr/transcribe")
async def transcribe_audio(
    audio_file: UploadFile = File(...),
    language: Optional[str] = None
):
    """Transcribe audio file to text"""
    try:
        # Validate file
        if not audio_file.content_type.startswith('audio/'):
            raise HTTPException(status_code=400, detail="File must be audio format")
        
        # Read audio file
        audio_bytes = await audio_file.read()
        
        # Transcribe
        result = asr_instance.transcribe_from_bytes(audio_bytes, language)
        
        return {
            "text": result.text,
            "language": result.language,
            "confidence": result.confidence,
            "processing_time": result.processing_time,
            "segments": result.segments
        }
        
    except Exception as e:
        logger.error(f"ASR transcription failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/asr/languages")
async def get_asr_languages():
    """Get supported ASR languages"""
    return {"languages": asr_instance.get_supported_languages()}

# LLM Endpoints
@router.post("/llm/chat")
async def chat_completion(request: ConversationRequest):
    """Process chat message"""
    try:
        response = await agent_instance.process_message(
            user_input=request.message,
            language=request.language,
            context={}
        )
        
        return {
            "response": response.text,
            "intent": response.intent,
            "confidence": response.confidence,
            "language": response.language,
            "prosody_hints": response.prosody_hints,
            "processing_time": response.processing_time
        }
        
    except Exception as e:
        logger.error(f"Chat completion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/llm/conversation-history")
async def get_conversation_history():
    """Get conversation history"""
    try:
        history = agent_instance.get_conversation_history()
        return {"history": history}
        
    except Exception as e:
        logger.error(f"Failed to get conversation history: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/llm/clear-history")
async def clear_conversation_history():
    """Clear conversation history"""
    try:
        agent_instance.clear_memory()
        return {"message": "Conversation history cleared"}
        
    except Exception as e:
        logger.error(f"Failed to clear conversation history: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# TTS Endpoints
@router.post("/tts/synthesize")
async def synthesize_text(request: TextInput):
    """Synthesize text to speech"""
    try:
        result = await tts_instance.synthesize_text(
            text=request.text,
            language=request.language,
            prosody_hints=request.context.get("prosody_hints", {})
        )
        
        return {
            "audio_path": result.audio_path,
            "language": result.language,
            "voice": result.voice,
            "duration": result.duration,
            "processing_time": result.processing_time
        }
        
    except Exception as e:
        logger.error(f"TTS synthesis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/tts/audio/{filename}")
async def get_audio_file(filename: str):
    """Serve audio file"""
    try:
        file_path = settings.AUDIO_OUTPUT_DIR / filename
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Audio file not found")
        
        return FileResponse(
            path=str(file_path),
            media_type="audio/mpeg",
            filename=filename
        )
        
    except Exception as e:
        logger.error(f"Failed to serve audio file: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/tts/voices")
async def get_available_voices(language: Optional[str] = None):
    """Get available TTS voices"""
    try:
        voices = tts_instance.get_available_voices(language)
        return {"voices": voices}
        
    except Exception as e:
        logger.error(f"Failed to get voices: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Voice Agent Endpoints
@router.post("/voice-agent/process")
async def process_voice_input(
    audio_file: UploadFile = File(...),
    language: Optional[str] = "en"
):
    """Complete voice processing pipeline: ASR -> LLM -> TTS"""
    try:
        # Step 1: ASR
        audio_bytes = await audio_file.read()
        asr_result = asr_instance.transcribe_from_bytes(audio_bytes, language)
        
        # Step 2: LLM
        llm_response = await agent_instance.process_message(
            user_input=asr_result.text,
            language=asr_result.language,
            context={}
        )
        
        # Step 3: TTS
        tts_result = await tts_instance.synthesize_text(
            text=llm_response.text,
            language=llm_response.language,
            prosody_hints=llm_response.prosody_hints
        )
        
        return {
            "transcription": {
                "text": asr_result.text,
                "language": asr_result.language,
                "confidence": asr_result.confidence
            },
            "response": {
                "text": llm_response.text,
                "intent": llm_response.intent,
                "confidence": llm_response.confidence
            },
            "audio": {
                "path": tts_result.audio_path,
                "duration": tts_result.duration,
                "voice": tts_result.voice
            },
            "total_processing_time": (
                asr_result.processing_time + 
                llm_response.processing_time + 
                tts_result.processing_time
            )
        }
        
    except Exception as e:
        logger.error(f"Voice processing pipeline failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/voice-agent/create")
async def create_voice_agent(config: VoiceAgentConfig):
    """Create a new voice agent configuration"""
    try:
        # Save agent configuration
        agent_config = {
            "name": config.name,
            "description": config.description,
            "language": config.language,
            "voice": config.voice,
            "personality": config.personality,
            "system_prompt": config.system_prompt,
            "created_at": None
        }
        
        # Save to file (in production, this would go to a database)
        config_file = settings.DATA_DIR / "agents" / f"{config.name.lower().replace(' ', '_')}.json"
        config_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_file, "w") as f:
            json.dump(agent_config, f, indent=2)
        
        return {"message": f"Voice agent '{config.name}' created successfully", "config": agent_config}
        
    except Exception as e:
        logger.error(f"Failed to create voice agent: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/voice-agent/list")
async def list_voice_agents():
    """List all voice agents"""
    try:
        agents_dir = settings.DATA_DIR / "agents"
        agents = []
        
        if agents_dir.exists():
            for config_file in agents_dir.glob("*.json"):
                with open(config_file) as f:
                    agent_config = json.load(f)
                    agents.append(agent_config)
        
        return {"agents": agents}
        
    except Exception as e:
        logger.error(f"Failed to list voice agents: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# WebSocket endpoint for real-time conversation
@router.websocket("/ws/conversation")
async def websocket_conversation(websocket: WebSocket):
    """WebSocket endpoint for real-time conversation"""
    await websocket.accept()
    
    try:
        while True:
            # Receive message
            data = await websocket.receive_text()
            message_data = json.loads(data)
            
            # Process message
            response = await agent_instance.process_message(
                user_input=message_data["message"],
                language=message_data.get("language", "en"),
                context=message_data.get("context", {})
            )
            
            # Send response
            await websocket.send_text(json.dumps({
                "type": "response",
                "text": response.text,
                "intent": response.intent,
                "confidence": response.confidence,
                "language": response.language,
                "processing_time": response.processing_time
            }))
            
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.send_text(json.dumps({
            "type": "error",
            "message": str(e)
        }))

# Statistics and monitoring
@router.get("/stats")
async def get_platform_stats():
    """Get platform usage statistics"""
    try:
        # This would typically pull from a database or monitoring system
        stats = {
            "total_conversations": 0,
            "total_audio_processed": 0,
            "avg_response_time": 0.0,
            "supported_languages": len(settings.SUPPORTED_LANGUAGES),
            "active_agents": 0,
            "uptime": "0h 0m"
        }
        
        return stats
        
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))
