"""
JARVIS — WebSocket Tests (Milestone 2)
========================================
Verifies the WebSocket message routing, connection tracking,
heartbeat exchanges, and mock AI response states.
Run with: pytest tests/test_websocket.py -v
"""

import pytest
from fastapi.testclient import TestClient

from backend.main import app


def test_websocket_connection_and_heartbeat():
    """
    Test that a client can connect, receives the initial idle status,
    and can ping-pong heartbeat successfully.
    """
    client = TestClient(app)
    with client.websocket_connect("/ws/jarvis") as websocket:
        # Step 1: Initial status message
        initial_msg = websocket.receive_json()
        assert initial_msg["type"] == "status"
        assert initial_msg["state"] == "idle"
        assert "client_id" in initial_msg

        # Step 2: Send ping, expect pong
        websocket.send_json({"type": "ping"})
        pong_msg = websocket.receive_json()
        assert pong_msg["type"] == "pong"


def test_websocket_text_message():
    """
    Test sending a text message payload.
    It should transit through the states: processing -> ai_response -> idle.
    """
    client = TestClient(app)
    with client.websocket_connect("/ws/jarvis") as websocket:
        # Consume startup status message
        _ = websocket.receive_json()

        # Send a text message
        payload = {
            "type": "text_message",
            "content": "Hello JARVIS",
            "session_id": "test_session_123"
        }
        websocket.send_json(payload)

        # 1. State changes to processing
        msg1 = websocket.receive_json()
        assert msg1["type"] == "status"
        assert msg1["state"] == "processing"

        # 2. Receives the Gemini AI response (offline mode in tests)
        msg2 = websocket.receive_json()
        assert msg2["type"] == "ai_response"
        assert "OFFLINE MODE" in msg2["text"]
        assert "Hello JARVIS" in msg2["text"] or "HELLO JARVIS" in msg2["text"]
        assert msg2["session_id"] == "test_session_123"

        # 3. State reverts back to idle
        msg3 = websocket.receive_json()
        assert msg3["type"] == "status"
        assert msg3["state"] == "idle"


def test_websocket_voice_chunk():
    """
    Test sending a voice chunk updates status to transcribing.
    """
    client = TestClient(app)
    with client.websocket_connect("/ws/jarvis") as websocket:
        # Consume startup status message
        _ = websocket.receive_json()

        # Send a mock voice chunk
        websocket.send_json({
            "type": "voice_chunk",
            "data": "SGVsbG8gd29ybGQ=",  # base64 for "Hello world"
            "session_id": "session_abc"
        })

        # Expect transcribing state
        msg = websocket.receive_json()
        assert msg["type"] == "status"
        assert msg["state"] == "transcribing"


def test_websocket_invalid_json():
    """
    Test sending invalid JSON format triggers an error response.
    """
    client = TestClient(app)
    with client.websocket_connect("/ws/jarvis") as websocket:
        # Consume startup status message
        _ = websocket.receive_json()

        # Send invalid non-JSON text
        websocket.send_text("not-a-json-payload")

        # Expect error message
        msg = websocket.receive_json()
        assert msg["type"] == "error"
        assert "JSON" in msg["message"]


def test_websocket_missing_type():
    """
    Test sending a JSON payload without type triggers validation error.
    """
    client = TestClient(app)
    with client.websocket_connect("/ws/jarvis") as websocket:
        # Consume startup status message
        _ = websocket.receive_json()

        # Send payload without 'type' field
        websocket.send_json({"content": "Hello"})

        # Expect error message
        msg = websocket.receive_json()
        assert msg["type"] == "error"
        assert "type" in msg["message"]
