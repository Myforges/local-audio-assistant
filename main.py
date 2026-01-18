"""
Local Audio Assistant — FastAPI Backend Server
Integrates Qwen LLM (vLLM) + XTTS-v2 TTS
"""
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from config import settings
from routes import health, chat, tts, models, voices
from engine.llm_engine import llm_engine
from engine.tts_engine import tts_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle hooks."""
    print("🚀 Starting Local Audio Assistant Backend...")
    print(f"   LLM Model: {settings.llm_model}")
    print(f"   TTS Model: {settings.tts_model}")
    
    # Engines are lazy-loaded on first request
    yield
    
    # Cleanup
    print("🛑 Shutting down...")
    await llm_engine.shutdown()
    await tts_engine.shutdown()


app = FastAPI(
    title="Local Audio Assistant API",
    description="Local voice AI with Qwen LLM and XTTS-v2 TTS",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(health.router, prefix="/api", tags=["Health"])
app.include_router(chat.router, prefix="/api", tags=["Chat"])
app.include_router(tts.router, prefix="/api", tags=["TTS"])
app.include_router(models.router, prefix="/api", tags=["Models"])
app.include_router(voices.router, prefix="/api", tags=["Voices"])


@app.get("/")
async def root():
    return {
        "name": "Local Audio Assistant",
        "status": "running",
        "docs": "/docs",
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
