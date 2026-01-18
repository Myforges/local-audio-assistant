# Voice Reference Files

This directory contains voice reference audio files for F5-TTS voice cloning.

## How Voice Cloning Works

F5-TTS uses "zero-shot" voice cloning - it can replicate any voice from just a short audio sample.

## Adding Voice Files

1. **Format**: WAV files (16-bit, mono or stereo)
2. **Length**: 5-15 seconds of clear speech works best
3. **Quality**: High quality, minimal background noise
4. **Naming**: Use descriptive names like `narrator_en.wav`, `female_zh.wav`

## File Naming Convention

- `default_en.wav` - Default English voice (required)
- `default_zh.wav` - Default Chinese voice (optional)
- `{name}_{language}.wav` - Custom voices

## Quick Start

To get started, record a short audio clip saying:

**English:**
> "Hello, this is a sample of my voice for reference. I am speaking clearly and naturally."

**Chinese:**
> "你好，这是我的声音样本，用于参考。我正在清晰自然地说话。"

Save as `default_en.wav` or `default_zh.wav` in this directory.

## Using Bundled Examples

F5-TTS includes example reference files. You can copy them from:
```
python -c "from importlib.resources import files; print(files('f5_tts').joinpath('infer/examples/basic'))"
```
