"""TTS Engine - F5-TTS Text-to-Speech with Voice Cloning"""
import asyncio
import io
import os
from pathlib import Path
from typing import Optional
import numpy as np
import soundfile as sf
from f5_tts.api import F5TTS
from config import settings, VOICES_DIR


# Default reference texts for language detection
DEFAULT_REF_TEXTS = {
    "en": "Hello, this is a sample of my voice for reference.",
    "zh": "你好，这是我的声音样本，用于参考。",
}


class TTSEngine:
    def __init__(self):
        self._tts: Optional[F5TTS] = None
        self._lock = asyncio.Lock()
        self._loading = False
    
    @property
    def is_ready(self) -> bool:
        return self._tts is not None and not self._loading
    
    @property
    def available_voices(self) -> list[str]:
        """List available voice reference files."""
        if not VOICES_DIR.exists():
            return []
        return [f.stem for f in VOICES_DIR.glob("*.wav")]
    
    async def load_model(self) -> None:
        if self._tts is not None:
            return
        
        async with self._lock:
            self._loading = True
            try:
                print("Loading F5-TTS model...")
                # F5TTS() with no args uses F5TTS_v1_Base by default
                # Can pass model="F5TTS_v1_Base" or model="E2TTS_Base"
                self._tts = await asyncio.to_thread(
                    lambda: F5TTS()
                )
                print("F5-TTS model loaded")
            finally:
                self._loading = False
    
    async def synthesize(
        self, 
        text: str, 
        speaker: str = None, 
        language: str = "en",
        ref_text: str = None
    ) -> bytes:
        if not self.is_ready:
            await self.load_model()
        
        # Resolve reference audio path
        ref_audio_path = self._resolve_voice_path(speaker, language)
        print(f"[TTS] Using voice: {speaker} -> {ref_audio_path}")
        
        # Use appropriate reference text
        if ref_text is None:
            # Check if a .txt file exists for this voice
            txt_path = ref_audio_path.with_suffix(".txt")
            if txt_path.exists():
                try:
                    ref_text = txt_path.read_text(encoding="utf-8").strip()
                except Exception:
                    pass
            
            # If still None, use fallback
            if not ref_text:
                ref_text = DEFAULT_REF_TEXTS.get(language, DEFAULT_REF_TEXTS["en"])
        
        # Generate audio
        # Note: F5-TTS returns [Reference Audio + Generated Audio]
        # UPDATE: F5-TTS library seems to internally strip the reference, 
        # but sometimes leaks slightly. We returned to raw output to avoid cutting the response.
        wav, sr, _ = await asyncio.to_thread(
            lambda: self._tts.infer(
                ref_file=str(ref_audio_path),
                ref_text=ref_text,
                gen_text=text,
            )
        )
        
        # Convert to WAV bytes
        buffer = io.BytesIO()
        sf.write(buffer, wav, sr, format='WAV')
        buffer.seek(0)
        return buffer.read()
    
    def _resolve_voice_path(self, speaker: str = None, language: str = "en") -> Path:
        """Resolve voice name to audio file path."""
        if speaker is None:
            speaker = settings.default_voice
        
        # If it's already a full path, use it
        if os.path.exists(speaker):
            return Path(speaker)
        
        # Look for file in voices directory (with .wav extension)
        voice_path = VOICES_DIR / f"{speaker}.wav"
        if voice_path.exists():
            return voice_path
        
        # Try the name directly (might already have extension)
        voice_path = VOICES_DIR / speaker
        if voice_path.exists():
            return voice_path
        
        # Fallback to default in voices dir
        default_path = VOICES_DIR / f"{settings.default_voice}.wav"
        if default_path.exists():
            return default_path
        
        # Final fallback: use F5-TTS bundled example
        try:
            from importlib.resources import files
            # Try to match the language
            bundled_example = files("f5_tts").joinpath(f"infer/examples/basic/basic_ref_{language}.wav")
            if bundled_example.is_file():
                print(f"Using bundled F5-TTS example voice for {language} (add custom voice to {VOICES_DIR})")
                return Path(str(bundled_example))
            
            # Fallback to English if specific language not found
            bundled_example_en = files("f5_tts").joinpath("infer/examples/basic/basic_ref_en.wav")
            if bundled_example_en.is_file():
                print(f"Using bundled F5-TTS example voice (add custom voice to {VOICES_DIR})")
                return Path(str(bundled_example_en))
        except Exception:
            pass
        
        raise FileNotFoundError(f"Voice file not found: {speaker}. Add a .wav file to {VOICES_DIR}")
    
    async def preview_voice(self, speaker: str, language: str = "en") -> bytes:
        """Generate a short preview for a voice."""
        preview_texts = {
            "en": "Hello! This is a preview of this voice.",
            "zh": "你好！这是这个声音的预览。",
        }
        preview_text = preview_texts.get(language, preview_texts["en"])
        return await self.synthesize(preview_text, speaker, language)
    
    async def transcribe_audio(self, audio_path: str) -> str:
        """Transcribe audio file using Whisper (via F5-TTS)."""
        if not self.is_ready:
            await self.load_model()
        
        return await asyncio.to_thread(
            lambda: self._tts.transcribe(ref_audio=audio_path)
        )

    async def shutdown(self) -> None:
        if self._tts is not None:
            del self._tts
            self._tts = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


tts_engine = TTSEngine()
