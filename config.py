"""
Server Configuration for Local Audio Assistant
"""
from pathlib import Path
from pydantic_settings import BaseSettings
from typing import Literal
import json

# Paths
SERVER_DIR = Path(__file__).parent.resolve()
MODELS_DIR = SERVER_DIR / "models"
VOICES_DIR = SERVER_DIR / "voices"
USER_CONFIG_FILE = SERVER_DIR / "user_config.json"

# Ensure directories exist
MODELS_DIR.mkdir(exist_ok=True)
VOICES_DIR.mkdir(exist_ok=True)
(MODELS_DIR / "llm").mkdir(exist_ok=True)
(MODELS_DIR / "tts").mkdir(exist_ok=True)


def load_user_config() -> dict:
    """Load user configuration from JSON file."""
    if USER_CONFIG_FILE.exists():
        try:
            return json.loads(USER_CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_user_config(config: dict) -> None:
    """Save user configuration to JSON file."""
    try:
        USER_CONFIG_FILE.write_text(json.dumps(config, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"Failed to save user config: {e}")


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # Server
    host: str = "0.0.0.0"
    port: int = 9000
    debug: bool = False
    
    # LLM Configuration
    llm_model: str = "Qwen/Qwen2.5-3B-Instruct"
    llm_max_model_len: int = 4096
    llm_gpu_memory_utilization: float = 0.5  # Reserve VRAM for TTS
    
    # Available models for switching
    available_llm_models: list[str] = [
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-14B-Instruct",
    ]
    
    # TTS Configuration (F5-TTS)
    tts_model: str = "F5TTS_v1_Base"  # Or "E2TTS_Base"
    tts_device: Literal["cuda", "cpu"] = "cuda"
    
    # Default reference voice audio (filename in voices/ directory)
    _default_voice: str = "default_en"
    
    @property
    def default_voice(self) -> str:
        """Get default voice, checking user config first."""
        user_config = load_user_config()
        return user_config.get("default_voice", self._default_voice)
    
    @default_voice.setter
    def default_voice(self, value: str) -> None:
        """Set default voice and persist to user config."""
        user_config = load_user_config()
        user_config["default_voice"] = value
        save_user_config(user_config)
    
    class Config:
        env_prefix = "LAA_"  # Local Audio Assistant
        env_file = ".env"


settings = Settings()
