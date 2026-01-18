"""TTS synthesis endpoint"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from typing import Optional
from engine.tts_engine import tts_engine

router = APIRouter()


class TTSRequest(BaseModel):
    text: str
    speaker: Optional[str] = None  # Voice name or path to reference audio
    language: str = "zh"  # Default to Chinese
    ref_text: Optional[str] = None  # Optional: transcription of reference audio


@router.post("/tts")
async def synthesize_speech(request: TTSRequest):
    try:
        audio = await tts_engine.synthesize(
            text=request.text,
            speaker=request.speaker,
            language=request.language,
            ref_text=request.ref_text,
        )
        return Response(content=audio, media_type="audio/wav")
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
