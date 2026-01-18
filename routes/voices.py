from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import Response
from pydantic import BaseModel
import shutil
from engine.tts_engine import tts_engine
from config import settings, VOICES_DIR

router = APIRouter()


# Default bundled voice when no custom voices exist
BUNDLED_VOICE_ID = "default"


class VoiceInfo(BaseModel):
    id: str
    name: str
    is_default: bool


class VoicesResponse(BaseModel):
    current: str
    available: list[VoiceInfo]


@router.get("/voices")
async def list_voices() -> VoicesResponse:
    voices = tts_engine.available_voices
    
    # If no custom voices, provide the bundled default
    if not voices:
        voices = [BUNDLED_VOICE_ID]
    
    default_id = settings.default_voice.replace(".wav", "")
    # If default doesn't exist, use first available
    if default_id not in voices:
        default_id = voices[0] if voices else BUNDLED_VOICE_ID
    
    return VoicesResponse(
        current=default_id,
        available=[
            VoiceInfo(
                id=v, 
                name=v.replace("_", " ").title(),
                is_default=(v == default_id)
            )
            for v in voices
        ]
    )


@router.get("/voices/{voice_id}/preview")
async def preview_voice(voice_id: str, language: str = "zh"):
    """Generate a preview of the specified voice.
    
    Uses bundled F5-TTS example if no custom voices exist.
    """
    available = tts_engine.available_voices
    
    # Allow 'default' even if not in available_voices (uses bundled)
    valid_voices = available if available else [BUNDLED_VOICE_ID]
    
    if voice_id not in valid_voices and voice_id != BUNDLED_VOICE_ID:
        raise HTTPException(
            status_code=404, 
            detail=f"Voice not found: {voice_id}. Available: {valid_voices}"
        )
    
    try:
        audio = await tts_engine.preview_voice(voice_id, language)
        return Response(content=audio, media_type="audio/wav")
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/voices")
async def upload_voice(file: UploadFile = File(...)):
    """Upload a new voice sample (.wav) and auto-transcribe it."""
    # Strict 10MB limit check could/should be done, but we'll trust users for now
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(400, "Only .wav files are supported")
    
    # Sanitize filename (basic)
    safe_name = "".join([c for c in file.filename if c.isalnum() or c in "._-"])
    voice_name = safe_name.rsplit(".", 1)[0]
    
    file_path = VOICES_DIR / safe_name
    
    try:
        # Save audio
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Transcribe
        print(f"Transcribing voice: {safe_name}...")
        # We need to ensure engine is loaded, transcribe_audio handles this
        text = await tts_engine.transcribe_audio(str(file_path))
        
        # If transcription failed or empty
        if not text:
            text = "Hello, this is my voice." # Fallback
        
        print(f"Transcription for {voice_name}: {text}")
        
        # Save text
        txt_path = file_path.with_suffix(".txt")
        txt_path.write_text(text, encoding="utf-8")
        
        # Set as default
        settings.default_voice = voice_name
        
        return {
            "status": "success",
            "voice_id": voice_name,
            "transcription": text,
            "message": f"Voice set as default. Transcription: {text}"
        }
        
    except Exception as e:
        # Cleanup on error
        if file_path.exists():
            try:
                file_path.unlink()
            except:
                pass
        raise HTTPException(500, f"Failed to process voice: {str(e)}")
