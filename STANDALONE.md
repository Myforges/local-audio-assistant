# Mono Server - Standalone Package

## Files to Copy

Copy the entire `server/` folder to your GPU machine. The folder contains:

```
server/
├── main.py
├── config.py
├── requirements.txt
├── start_server.bat      (new - double-click to run)
├── README.md             (new - documentation)
├── engine/
├── routes/
├── models/               (or let it download fresh)
└── voices/               (include your custom voices)
```

## On Your GPU Machine

1. Place the `server/` folder anywhere (e.g., `D:\Apps\mono-server\`)
2. Double-click `start_server.bat`
3. Wait for models to download (first run only)
4. Server runs at `http://YOUR_IP:9000`

## On Your Phone/App

Configure the app's endpoints to point to your server:
- Chat API: `http://YOUR_GPU_PC_IP:9000/api/chat`
- TTS API: `http://YOUR_GPU_PC_IP:9000/api/tts`

Replace `YOUR_GPU_PC_IP` with your actual IP address (e.g., `192.168.1.100`)
