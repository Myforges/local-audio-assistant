"""
LLM Engine - Transformers-based Qwen Inference with Model Switching
Optimized for RTX 5090 (32GB VRAM)
"""
import asyncio
from typing import Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import settings, MODELS_DIR


class LLMEngine:
    """Manages Qwen LLM inference with dynamic model switching."""
    
    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._current_model: Optional[str] = None
        self._lock = asyncio.Lock()
        self._loading = False
    
    @property
    def is_ready(self) -> bool:
        return self._model is not None and not self._loading
    
    @property
    def current_model(self) -> Optional[str]:
        return self._current_model
    
    async def load_model(self, model_name: Optional[str] = None) -> None:
        """Load or switch to a new model."""
        model_name = model_name or settings.llm_model
        
        if self._current_model == model_name and self._model is not None:
            return
        
        async with self._lock:
            self._loading = True
            try:
                # Unload current model if switching
                if self._model is not None:
                    print(f"Unloading model: {self._current_model}")
                    del self._model
                    del self._tokenizer
                    self._model = None
                    self._tokenizer = None
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                
                print(f"Loading model: {model_name}")
                cache_dir = str(MODELS_DIR / "llm")
                
                # Load tokenizer
                self._tokenizer = await asyncio.to_thread(
                    lambda: AutoTokenizer.from_pretrained(
                        model_name,
                        cache_dir=cache_dir,
                        trust_remote_code=True,
                    )
                )
                
                # Load model with optimal settings for RTX 5090
                self._model = await asyncio.to_thread(
                    lambda: AutoModelForCausalLM.from_pretrained(
                        model_name,
                        cache_dir=cache_dir,
                        trust_remote_code=True,
                        torch_dtype=torch.bfloat16,
                        device_map="auto",
                    )
                )
                
                self._current_model = model_name
                print(f"Model loaded: {model_name}")
                
            finally:
                self._loading = False
    
    async def generate(
        self,
        messages: list[dict],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Generate response for chat messages."""
        if not self.is_ready:
            await self.load_model()
        
        # Format messages using tokenizer's chat template
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)
        
        # Generate
        outputs = await asyncio.to_thread(
            lambda: self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        )
        
        # Decode only the new tokens
        response = self._tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True,
        )
        
        return response.strip()
    
    async def shutdown(self) -> None:
        """Clean up resources."""
        if self._model is not None:
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


llm_engine = LLMEngine()
