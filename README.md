# Mono Server - Local AI Voice Backend

A standalone Python backend providing LLM chat and Text-to-Speech (TTS) APIs for the Mono voice assistant.

## Features

- **LLM Chat API**: Powered by Qwen2.5 models via vLLM
- **TTS API**: High-quality voice synthesis via F5-TTS
- **Voice Cloning**: Upload custom voice samples
- **GPU Accelerated**: Optimized for NVIDIA GPUs

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support (8GB+ VRAM recommended)
- Windows 10/11

## Quick Start

1. **Start the server:**
   ```bash
   # Windows
   start_server.bat
   
   # Or manually
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   python main.py
   ```

2. **Server will be available at:**
   - API: `http://localhost:9000`
   - Docs: `http://localhost:9000/docs`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/chat` | POST | LLM chat completion |
| `/api/tts` | POST | Text-to-speech |
| `/api/voices` | GET | List available voices |
| `/api/voices` | POST | Upload new voice |
| `/api/voices/{id}/preview` | GET | Preview a voice |
| `/api/models` | GET | List available models |

## Configuration

Environment variables (prefix `LAA_`):

| Variable | Default | Description |
|----------|---------|-------------|
| `LAA_HOST` | 0.0.0.0 | Server bind address |
| `LAA_PORT` | 9000 | Server port |
| `LAA_LLM_MODEL` | Qwen/Qwen2.5-3B-Instruct | Default LLM model |

## Connecting from Other Devices

1. Find your PC's local IP:
   ```bash
   ipconfig
   ```
   Look for `IPv4 Address` (e.g., `192.168.1.100`)

2. Configure your frontend/app to use:
   ```
   http://192.168.1.100:9000
   ```

3. Make sure Windows Firewall allows port 9000.

## Directory Structure

```
server/
├── main.py              # FastAPI entry point
├── config.py            # Configuration settings
├── requirements.txt     # Python dependencies
├── start_server.bat     # Windows startup script
├── engine/              # Core engines
│   ├── llm_engine.py    # vLLM wrapper
│   └── tts_engine.py    # F5-TTS wrapper
├── routes/              # API routes
│   ├── chat.py
│   ├── tts.py
│   └── voices.py
├── models/              # Downloaded model weights
│   ├── llm/
│   └── tts/
└── voices/              # Voice reference files
```

## License

MIT
