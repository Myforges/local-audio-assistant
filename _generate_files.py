"""Generate complete backend files for Local Audio Assistant."""
from pathlib import Path

SERVER_DIR = Path(__file__).parent

STOP_TOKEN = "<" + "|im_end|" + ">"

# ===== LLM ENGINE =====
llm_engine = f'''"""
LLM Engine - vLLM-based Qwen Inference with Model Switching
"""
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
                    print(f"Unloading model: {{self._current_model}}")
                    del self._llm
                    self._llm = None
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                print(f"Loading model: {{model_name}}")
                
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
                print(f"Model loaded: {{model_name}}")
            finally:
                self._loading = False
    
    async def generate(
        self,
        messages: list[dict],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        if not self.is_ready:
            await self.load_model()
        
        prompt = self._format_messages(messages)
        
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=["{STOP_TOKEN}", "
