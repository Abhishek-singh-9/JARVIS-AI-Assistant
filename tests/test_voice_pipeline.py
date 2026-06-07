"""
JARVIS — Voice Pipeline WebSocket Integration Tests (Milestone 5)
==================================================================
Tests the full audio pipeline via WebSocket:
  audio_input message → STT → wake word → Gemini → TTS → audio_response

Uses FastAPI TestClient with WebSocket support and mocked subsystems
so tests run without real Whisper models, Gemini API keys, or Edge-TTS.

Run with: pytest tests/test_voice_pipeline.py -v
"""

import base64
import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from backend.main import app


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def valid_audio_b64() -> str:
    """Minimal WAV header bytes encoded as base64, simulating browser audio output."""
    # RIFF WAV stub — just enough bytes to not crash base64 decode
    wav_stub = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
    return base64.b64encode(wav_stub).decode()


@pytest.fixture
def audio_input_message(valid_audio_b64) -> dict:
    """Standard audio_input WebSocket message payload."""
    return {
        "type": "audio_input",
        "data": valid_audio_b64,
        "format": "wav",
        "session_id": "test_session",
    }


def collect_ws_messages(ws, count: int = 8) -> list[dict]:
    """Collect up to `count` WebSocket messages, stopping at audio_response or error."""
    messages = []
    for _ in range(count):
        try:
            msg = ws.receive_json()
            messages.append(msg)
            # Stop collecting once we have a terminal message
            if msg.get("type") in ("audio_response", "error"):
                break
        except Exception:
            break
    return messages


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_pipeline_success_path(audio_input_message):
    """
    Success path: valid audio → transcription with wake word → Gemini → TTS →
    audio_response with audio_url returned to client.
    """
    with (
        patch(
            "backend.voice.speech_to_text.stt_handler.transcribe_audio_bytes",
            return_value="hey jarvis check system status",
        ),
        patch(
            "backend.ai.gemini_handler.gemini_handler.generate_response",
            new=AsyncMock(return_value={"text": "All systems online, sir.", "tool_calls": []}),
        ),
        patch(
            "backend.voice.text_to_speech.tts_handler.synthesize_speech",
            new=AsyncMock(return_value="speech_test123abc.mp3"),
        ),
    ):
        with TestClient(app).websocket_connect("/ws/jarvis") as ws:
            ws.receive_json()  # consume initial status: idle

            ws.send_json(audio_input_message)
            messages = collect_ws_messages(ws)

        msg_types = [m["type"] for m in messages]

        assert "transcription_result" in msg_types, (
            f"Expected transcription_result in messages: {msg_types}"
        )
        assert "audio_response" in msg_types, (
            f"Expected audio_response in messages: {msg_types}"
        )

        audio_resp = next(m for m in messages if m["type"] == "audio_response")
        assert audio_resp["audio_url"] == "/static/audio/speech_test123abc.mp3"
        assert audio_resp["text"] == "All systems online, sir."


def test_pipeline_wake_word_not_detected(audio_input_message):
    """
    Wake word not detected: transcription succeeds but no wake word →
    client receives transcription_result and status: idle, but NO audio_response.
    """
    with patch(
        "backend.voice.speech_to_text.stt_handler.transcribe_audio_bytes",
        return_value="what is the weather today",
    ):
        with TestClient(app).websocket_connect("/ws/jarvis") as ws:
            ws.receive_json()  # consume initial status: idle

            ws.send_json(audio_input_message)
            messages = collect_ws_messages(ws, count=6)

    msg_types = [m["type"] for m in messages]

    assert "transcription_result" in msg_types, "Should still send transcription"
    assert "audio_response" not in msg_types, "Should NOT send audio_response when wake word absent"

    # Final status should be idle
    status_msgs = [m for m in messages if m["type"] == "status"]
    assert any(m.get("state") == "idle" for m in status_msgs), (
        "Should return to idle state after no wake word"
    )


def test_pipeline_stt_failure(audio_input_message):
    """
    STT failure: transcribe_audio_bytes returns None →
    client receives error message, no transcription_result or audio_response.
    """
    with patch(
        "backend.voice.speech_to_text.stt_handler.transcribe_audio_bytes",
        return_value=None,
    ):
        with TestClient(app).websocket_connect("/ws/jarvis") as ws:
            ws.receive_json()  # consume initial status: idle

            ws.send_json(audio_input_message)
            messages = collect_ws_messages(ws)

    msg_types = [m["type"] for m in messages]

    assert "error" in msg_types, f"Expected error message, got: {msg_types}"
    assert "transcription_result" not in msg_types, "Should not send transcription on STT failure"
    assert "audio_response" not in msg_types, "Should not send audio_response on STT failure"

    error_msg = next(m for m in messages if m["type"] == "error")
    assert "error" in error_msg, "Error message should have 'error' field"


def test_pipeline_tts_failure_graceful_degradation(audio_input_message):
    """
    TTS graceful degradation: STT and Gemini succeed, but TTS returns None →
    client receives audio_response with audio_url: null and the text response.
    """
    with (
        patch(
            "backend.voice.speech_to_text.stt_handler.transcribe_audio_bytes",
            return_value="hey jarvis status check",
        ),
        patch(
            "backend.ai.gemini_handler.gemini_handler.generate_response",
            new=AsyncMock(return_value={"text": "I am online.", "tool_calls": []}),
        ),
        patch(
            "backend.voice.text_to_speech.tts_handler.synthesize_speech",
            new=AsyncMock(return_value=None),
        ),
    ):
        with TestClient(app).websocket_connect("/ws/jarvis") as ws:
            ws.receive_json()  # consume initial status: idle

            ws.send_json(audio_input_message)
            messages = collect_ws_messages(ws)

    msg_types = [m["type"] for m in messages]

    # Should still deliver the audio_response — just without audio_url
    assert "audio_response" in msg_types, (
        f"Expected audio_response even on TTS failure: {msg_types}"
    )

    audio_resp = next(m for m in messages if m["type"] == "audio_response")
    assert audio_resp["audio_url"] is None, "audio_url should be null when TTS fails"
    assert audio_resp["text"] == "I am online.", "Text response should still be delivered"
    assert "error" in audio_resp, "Should include error field explaining TTS failure"


def test_pipeline_invalid_base64(audio_input_message):
    """
    Invalid base64: malformed audio data → client receives error message.
    """
    bad_message = {**audio_input_message, "data": "NOT_VALID_BASE64!!!"}

    with TestClient(app).websocket_connect("/ws/jarvis") as ws:
        ws.receive_json()  # consume initial status: idle

        ws.send_json(bad_message)
        messages = collect_ws_messages(ws)

    msg_types = [m["type"] for m in messages]
    assert "error" in msg_types, f"Expected error for invalid base64: {msg_types}"

    error_msg = next(m for m in messages if m["type"] == "error")
    assert "base64" in error_msg.get("error", "").lower() or "encoding" in error_msg.get("error", "").lower()


def test_pipeline_unsupported_audio_format(audio_input_message):
    """
    Unsupported audio format should return a descriptive error.
    """
    bad_message = {**audio_input_message, "format": "mp3"}

    with TestClient(app).websocket_connect("/ws/jarvis") as ws:
        ws.receive_json()  # consume initial status: idle

        ws.send_json(bad_message)
        messages = collect_ws_messages(ws)

    msg_types = [m["type"] for m in messages]
    assert "error" in msg_types, f"Expected error for unsupported format: {msg_types}"

    error_msg = next(m for m in messages if m["type"] == "error")
    assert "unsupported audio format" in error_msg.get("error", "").lower()
    assert "wav" in error_msg.get("error", "").lower()


def test_pipeline_chunked_audio_input_accumulates(valid_audio_b64):
    """
    Audio chunks should be buffered until final chunk and processed once.
    """
    chunk1 = {
        "type": "audio_input",
        "data": valid_audio_b64,
        "format": "wav",
        "session_id": "test_session",
        "chunked": True,
        "end_of_stream": False,
    }
    chunk2 = {
        "type": "audio_input",
        "data": valid_audio_b64,
        "format": "wav",
        "session_id": "test_session",
        "chunked": True,
        "end_of_stream": True,
    }

    mock_transcribe = MagicMock(return_value="hey jarvis check system status")
    with (
        patch(
            "backend.voice.speech_to_text.stt_handler.transcribe_audio_bytes",
            new=mock_transcribe,
        ),
        patch(
            "backend.ai.gemini_handler.gemini_handler.generate_response",
            new=AsyncMock(return_value={"text": "All systems online, sir.", "tool_calls": []}),
        ),
        patch(
            "backend.voice.text_to_speech.tts_handler.synthesize_speech",
            new=AsyncMock(return_value="speech_chunked_test.mp3"),
        ),
    ):
        with TestClient(app).websocket_connect("/ws/jarvis") as ws:
            ws.receive_json()  # consume initial status: idle

            ws.send_json(chunk1)
            first_msg = ws.receive_json()
            assert first_msg["type"] == "status"
            assert first_msg["state"] == "receiving"

            ws.send_json(chunk2)
            messages = collect_ws_messages(ws)

    assert mock_transcribe.call_count == 1
    combined_bytes = mock_transcribe.call_args[0][0]
    assert len(combined_bytes) > len(base64.b64decode(valid_audio_b64))

    msg_types = [m["type"] for m in messages]
    assert "audio_response" in msg_types, f"Expected audio_response after final chunk: {msg_types}"


def test_pipeline_voice_chunk_backward_compat(valid_audio_b64):
    """
    Backward compatibility: voice_chunk message type is forwarded to the same pipeline.
    """
    voice_chunk_msg = {
        "type": "voice_chunk",
        "data": valid_audio_b64,
        "format": "wav",
        "session_id": "test_session",
    }

    with (
        patch(
            "backend.voice.speech_to_text.stt_handler.transcribe_audio_bytes",
            return_value="hey jarvis hello",
        ),
        patch(
            "backend.ai.gemini_handler.gemini_handler.generate_response",
            new=AsyncMock(return_value={"text": "Hello, sir.", "tool_calls": []}),
        ),
        patch(
            "backend.voice.text_to_speech.tts_handler.synthesize_speech",
            new=AsyncMock(return_value="speech_compat_test.mp3"),
        ),
    ):
        with TestClient(app).websocket_connect("/ws/jarvis") as ws:
            ws.receive_json()  # consume initial status: idle

            ws.send_json(voice_chunk_msg)
            messages = collect_ws_messages(ws)

    msg_types = [m["type"] for m in messages]
    assert "audio_response" in msg_types, (
        f"voice_chunk should trigger full pipeline: {msg_types}"
    )
