# 🎵 AI Audio Generation & Analysis Platform

Developed during my internship at People Media Factory (MediaTech Company).

This is a full-stack AI-based Audio Processing platform integrating generative sound models, music analysis, and backend APIs.

---

## 🚀 Features

### 🔊 Text-to-SFX (AudioLDM)
- Generate sound effects from natural language prompts
- Implemented using pretrained AudioLDM model
- FastAPI backend integration

### 🎹 Key Analyzer
- Detect musical key from uploaded audio (WAV/MP3)
- Chromagram-based analysis using Librosa
- Scale detection (Major / Minor)

### 🎼 Key Converter
- Convert audio into selected root + scale
- Pitch shifting and audio merge logic
- WAV and MP3 output support

### 🎤 AI Lyrics Generator
- Prompt-based lyric generation
- MusicGen integration
- Text-to-Speech pipeline
- Voice cloning modules
- Audio mixing utilities

---

## 🛠 Tech Stack

- Python
- PyTorch
- FastAPI
- Librosa
- NumPy
- Pydub
- HuggingFace Transformers
- AudioLDM
- MusicGen
- HTML / CSS / JavaScript

---

## 🏗 Architecture

Frontend (UI)
      ↓
FastAPI Backend
      ↓
AI Models (AudioLDM / MusicGen)
      ↓
Audio Processing & Conversion
## 👨‍💻 Author

Aravind Naidu Yalla  
B.Tech CSE (Data Science)
