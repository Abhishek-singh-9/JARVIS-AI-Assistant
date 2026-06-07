# J.A.R.V.I.S — AI Voice Assistant

Just A Rather Very Intelligent System

A production-quality AI Voice Assistant 
inspired by Iron Man built with FastAPI, 
Groq AI, WebSockets, and Stark Industries 
HUD interface.

## Features
- Voice Recognition
- Voice Response  
- AI Brain (Groq Llama 3.3 70B)
- Real-time WebSocket Chat
- System Monitor (CPU RAM Network)
- Long-term Memory (ChromaDB)
- Stark Industries HUD UI

## Tech Stack
- Backend: Python FastAPI
- AI: Groq API (Llama 3.3 70B)
- Memory: ChromaDB
- Voice: Faster-Whisper + Edge-TTS
- Frontend: HTML CSS JavaScript
- Database: SQLite
- Real-time: WebSockets

## How To Run
1. git clone [your repo url]
2. cd jarvis
3. python -m venv venv
4. venv\Scripts\activate
5. pip install -r requirements.txt
6. pip install groq
7. Add Groq key to .env file
8. python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
9. Open 127.0.0.1:8000/static/index.html

## Developer
Abhishek Singh
1st Year B.Tech CSE AI & ML
