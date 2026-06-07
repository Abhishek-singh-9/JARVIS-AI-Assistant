import base64
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from backend.main import app

wav_stub = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
audio_b64 = base64.b64encode(wav_stub).decode()
msg = {"type": "audio_input", "data": audio_b64, "format": "wav", "session_id": "test_session"}

with patch('backend.voice.speech_to_text.stt_handler.transcribe_audio_bytes', return_value='hey jarvis status check'), \
     patch('backend.ai.gemini_handler.gemini_handler.generate_response', new=AsyncMock(return_value={'text':'I am online.', 'tool_calls':[]})), \
     patch('backend.voice.text_to_speech.tts_handler.synthesize_speech', new=AsyncMock(return_value=None)):
    with TestClient(app).websocket_connect('/ws/jarvis') as ws:
        print('connected')
        print('initial:', ws.receive_json())
        ws.send_json(msg)
        try:
            while True:
                print('recv next')
                print(ws.receive_json(timeout=5))
        except Exception as e:
            print('recv exception', type(e).__name__, e)
