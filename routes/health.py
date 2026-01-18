"""Health check endpoint"""
from fastapi import APIRouter
from engine.llm_engine import llm_engine
from engine.tts_engine import tts_engine
import torch

router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "llm": {
            "ready": llm_engine.is_ready,
            "model": llm_engine.current_model,
            "loading": llm_engine._loading,
        },
        "tts": {
            "ready": tts_engine.is_ready,
            "loading": tts_engine._loading,
        },
        "gpu": {
            "available": torch.cuda.is_available(),
            "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else None,
        }
    }
