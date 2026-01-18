"""Generate backend files - run with: python _generate.py"""
from pathlib import Path

SERVER_DIR = Path(__file__).parent
ENGINE_DIR = SERVER_DIR / "engine"
ROUTES_DIR = SERVER_DIR / "routes"

# Special tokens (constructed to avoid parsing issues)
IM_START = "<" + "|im_start|" + ">"
IM_END = "<" + "|im_end|" + ">"
EOF_TOKEN = "<" + "|endoftext|" + ">"

# ============== LLM ENGINE ==============
LLM_ENGINE = f'''"""LLM Engine - vLLM Qwen Inference with Model Switching"""
import asyncio
from typing import Optional
from vllm import LLM, SamplingParams
from config import settings, MODELS_DIR


class LLMEngine:
    def __init__(self):
        self._llm: Optional[LLM] = None
        self._current_model: Optional[str] = None
        self._lock = asyncio.Lock()
        self._loading = False
    
    @property
    def is_ready(self) -> bool:
        return self._llm is not None and not self._loading
    
    @property
    def current_model(self) -> Optional[str]:
        return self._current_model
    
    async def load_model(self, model_name: Optional[str] = None) -> None:
        model_name = model_name or settings.llm_model
        if self._current_model == model_name and self._llm is not None:
            return
        
        async with self._lock:
            self._loading = True
            try:
                if self._llm is not None:
                    del self._llm
                    self._llm = None
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                
                print(f"Loading LLM: {{model_name}}")
                self._llm = await asyncio.to_thread(
                    lambda: LLM(
                        model=model_name,
                        download_dir=str(MODELS_DIR / "llm"),
                        max_model_len=settings.llm_max_model_len,
                        gpu_memory_utilization=settings.llm_gpu_memory_utilization,
                        trust_remote_code=True,
                        dtype="bfloat16",
                    )
                )
                self._current_model = model_name
                print(f"LLM loaded: {{model_name}}")
            finally:
                self._loading = False
    
    async def generate(self, messages: list[dict], max_tokens: int = 256, temperature: float = 0.7, top_p: float = 0.9) -> str:
        if not self.is_ready:
            await self.load_model()
        
        prompt = self._format_messages(messages)
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=["{IM_END}", "{EOF_TOKEN}"],
        )
        
        outputs = await asyncio.to_thread(lambda: self._llm.generate([prompt], sampling_params))
        return outputs[0].outputs[0].text.strip()
    
    def _format_messages(self, messages: list[dict]) -> str:
        formatted = ""
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            formatted += f"{IM_START}{{role}}\\n{{content}}{IM_END}\\n"
        formatted += f"{IM_START}assistant\\n"
        return formatted
    
    async def shutdown(self) -> None:
        if self._llm is not None:
            del self._llm
            self._llm = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


llm_engine = LLMEngine()
'''

# ============== TTS ENGINE ==============
TTS_ENGINE = '''"""TTS Engine - XTTS-v2 Text-to-Speech with Voice Preview"""
import asyncio
import io
from typing import Optional
from TTS.api import TTS
from config import settings, MODELS_DIR, VOICES_DIR


# XTTS-v2 default speaker voices
XTTS_VOICES = [
    "Claribel Dervla",
    "Daisy Studious", 
    "Gracie Wise",
    "Tammie Ema",
    "Alison Dietlinde",
    "Ana Florence",
    "Annmarie Nele",
    "Asya Anara",
    "Brenda Stern",
    "Gitta Nikolina",
    "Henriette Usha",
    "Sofia Hellen",
    "Tammy Grit",
    "Tanja Adelina",
    "Vjollca Johnnie",
    "Andrew Chipper",
    "Badr Odhiambo",
    "Dionisio Schuyler",
    "Royston Min",
    "Viktor Eka",
    "Abrahan Mack",
    "Adde Michal",
    "Baldur Sansen",
    "Craig Gutsy",
    "Damien Black",
    "Gilberto Mathias",
    "Ilkin Urbansen",
    "Kazuhiko Atallah",
    "Ludvig Milivoj",
    "Suad Qasim",
    "Torcull Diarmuid",
    "Viktor Menelaos",
    "Zacharie Aimilios",
    "Nova Hogarth",
    "Maja Ruoho",
    "Uta Obando",
    "Lidiya Szekeres",
    "Chandra MacFarland",
    "Szofi Granger",
    "Camilla Holmstrom",
    "Lilya Stainthorpe",
    "Zofija Kendrick",
    "Narelle Moon",
    "Barbora MacLean",
    "Alexandra Hisakawa",
    "Alma Maria",
    "Rosemary Okafor",
    "Ige Kvansen",
    "Filip Traverse",
    "Damjan Chapman",
    "Wulf Carlevaro",
    "Aaron Dreschner",
    "Kumar Dahl",
    "Eugenio Matarese",
    "Ferran Sansen",
    "Xavier Hayasaka",
    "Luis Moray",
    "Marcos Rudaski"
]


class TTSEngine:
    def __init__(self):
        self._tts: Optional[TTS] = None
        self._lock = asyncio.Lock()
        self._loading = False
    
    @property
    def is_ready(self) -> bool:
        return self._tts is not None and not self._loading
    
    @property
    def available_voices(self) -> list[str]:
        return XTTS_VOICES
    
    async def load_model(self) -> None:
        if self._tts is not None:
            return
        
        async with self._lock:
            self._loading = True
            try:
                print("Loading TTS model...")
                self._tts = await asyncio.to_thread(
                    lambda: TTS(
                        model_name=settings.tts_model,
                        progress_bar=True,
                    ).to(settings.tts_device)
                )
                print("TTS model loaded")
            finally:
                self._loading = False
    
    async def synthesize(self, text: str, speaker: str = None, language: str = "en") -> bytes:
        if not self.is_ready:
            await self.load_model()
        
        speaker = speaker or settings.default_voice
        
        # Generate audio
        wav = await asyncio.to_thread(
            lambda: self._tts.tts(
                text=text,
                speaker=speaker,
                language=language,
            )
        )
        
        # Convert to WAV bytes
        buffer = io.BytesIO()
        import scipy.io.wavfile as wavfile
        import numpy as np
        wavfile.write(buffer, 24000, np.array(wav))
        buffer.seek(0)
        return buffer.read()
    
    async def preview_voice(self, speaker: str, language: str = "en") -> bytes:
        """Generate a short preview for a voice."""
        preview_text = f"Hello! This is a preview of the {speaker} voice."
        return await self.synthesize(preview_text, speaker, language)
    
    async def shutdown(self) -> None:
        if self._tts is not None:
            del self._tts
            self._tts = None
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


tts_engine = TTSEngine()
'''

# ============== ROUTES ==============
HEALTH_ROUTE = '''"""Health check endpoint"""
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
'''

CHAT_ROUTE = '''"""Chat completion endpoint"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from engine.llm_engine import llm_engine

router = APIRouter()


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str = None
    max_tokens: int = 256
    temperature: float = 0.7


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class ChatResponse(BaseModel):
    id: str = "chat-0"
    object: str = "chat.completion"
    choices: list[ChatChoice]
    model: str


@router.post("/chat")
async def chat_completion(request: ChatRequest) -> ChatResponse:
    try:
        # Switch model if requested
        if request.model and request.model != llm_engine.current_model:
            await llm_engine.load_model(request.model)
        
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        response_text = await llm_engine.generate(
            messages=messages,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )
        
        return ChatResponse(
            choices=[ChatChoice(message=ChatMessage(role="assistant", content=response_text))],
            model=llm_engine.current_model or "unknown",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
'''

TTS_ROUTE = '''"""TTS synthesis endpoint"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from engine.tts_engine import tts_engine

router = APIRouter()


class TTSRequest(BaseModel):
    text: str
    speaker_wav: str = None
    language: str = "en"


@router.post("/tts")
async def synthesize_speech(request: TTSRequest):
    try:
        audio = await tts_engine.synthesize(
            text=request.text,
            speaker=request.speaker_wav,
            language=request.language,
        )
        return Response(content=audio, media_type="audio/wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
'''

MODELS_ROUTE = '''"""Models management endpoint"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from config import settings
from engine.llm_engine import llm_engine

router = APIRouter()


class ModelInfo(BaseModel):
    id: str
    loaded: bool


class ModelsResponse(BaseModel):
    current: str | None
    available: list[ModelInfo]


class SwitchModelRequest(BaseModel):
    model: str


@router.get("/models")
async def list_models() -> ModelsResponse:
    return ModelsResponse(
        current=llm_engine.current_model,
        available=[
            ModelInfo(id=m, loaded=m == llm_engine.current_model)
            for m in settings.available_llm_models
        ]
    )


@router.post("/models/switch")
async def switch_model(request: SwitchModelRequest):
    if request.model not in settings.available_llm_models:
        raise HTTPException(status_code=400, detail=f"Unknown model: {request.model}")
    
    await llm_engine.load_model(request.model)
    return {"status": "ok", "model": llm_engine.current_model}
'''

VOICES_ROUTE = '''"""Voices management endpoint"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from engine.tts_engine import tts_engine, XTTS_VOICES
from config import settings

router = APIRouter()


class VoiceInfo(BaseModel):
    id: str
    name: str
    is_default: bool


class VoicesResponse(BaseModel):
    current: str
    available: list[VoiceInfo]


@router.get("/voices")
async def list_voices() -> VoicesResponse:
    return VoicesResponse(
        current=settings.default_voice,
        available=[
            VoiceInfo(id=v, name=v, is_default=v == settings.default_voice)
            for v in XTTS_VOICES
        ]
    )


@router.get("/voices/{voice_id}/preview")
async def preview_voice(voice_id: str):
    if voice_id not in XTTS_VOICES:
        raise HTTPException(status_code=404, detail=f"Voice not found: {voice_id}")
    
    try:
        audio = await tts_engine.preview_voice(voice_id)
        return Response(content=audio, media_type="audio/wav")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
'''


def main():
    # Write engine files
    (ENGINE_DIR / "llm_engine.py").write_text(LLM_ENGINE, encoding="utf-8")
    print("Created engine/llm_engine.py")
    
    (ENGINE_DIR / "tts_engine.py").write_text(TTS_ENGINE, encoding="utf-8")
    print("Created engine/tts_engine.py")
    
    # Write route files
    (ROUTES_DIR / "health.py").write_text(HEALTH_ROUTE, encoding="utf-8")
    print("Created routes/health.py")
    
    (ROUTES_DIR / "chat.py").write_text(CHAT_ROUTE, encoding="utf-8")
    print("Created routes/chat.py")
    
    (ROUTES_DIR / "tts.py").write_text(TTS_ROUTE, encoding="utf-8")
    print("Created routes/tts.py")
    
    (ROUTES_DIR / "models.py").write_text(MODELS_ROUTE, encoding="utf-8")
    print("Created routes/models.py")
    
    (ROUTES_DIR / "voices.py").write_text(VOICES_ROUTE, encoding="utf-8")
    print("Created routes/voices.py")
    
    print("\nAll files generated successfully!")


if __name__ == "__main__":
    main()
