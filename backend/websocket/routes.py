"""
JARVIS WebSocket Endpoints
============================
Handles incoming WebSocket connections, parses JSON payloads based on the
JARVIS message protocol, and dispatches requests to appropriate subsystems.

Audio Pipeline (Milestone 5):
  audio_input message → base64 decode → STT transcription → wake word check
  → Gemini AI → TTS synthesis → audio_response to client
"""

import base64
import json
import logging
import uuid
import time
from typing import Dict, Any, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.websocket.manager import ws_manager
from backend.ai.gemini_handler import gemini_handler
from backend.ai.memory_handler import memory_handler
from backend.database.connection import SessionLocal
from backend.database.crud import (
    get_or_create_default_user,
    get_conversation_history,
    save_conversation_message,
)
from backend.voice.speech_to_text import stt_handler
from backend.voice.text_to_speech import tts_handler
from backend.voice.wake_word import wake_word_detector

logger = logging.getLogger("jarvis.websocket.routes")
router = APIRouter()

# In-memory buffer storage for chunked audio uploads.
# Keyed by client_id to keep partial audio until the final chunk arrives.
client_audio_buffers: Dict[str, bytearray] = {}


async def _handle_audio_input(
    message: Dict[str, Any],
    client_id: str,
    user_id: str,
) -> None:
    """
    Orchestrates the full audio voice pipeline:
    1. Decode base64 audio bytes from message
    2. Transcribe via STT → send transcription_result to client
    3. Validate wake word — if absent, return to idle
    4. Strip wake word and forward cleaned query to Gemini AI
    5. Synthesize AI response via TTS
    6. Send audio_response (with audio_url) to client

    On any failure, sends an error message and returns gracefully.
    """
    audio_b64 = message.get("data", "")
    audio_format = message.get("format", "wav").lower()
    session_id = message.get("session_id", "default")

    supported_formats = {"wav", "webm"}
    if audio_format not in supported_formats:
        logger.error(f"[WS] Unsupported audio format '{audio_format}' from {client_id}")
        await ws_manager.send_personal_message(
            {
                "type": "error",
                "error": (
                    f"Unsupported audio format '{audio_format}'. Supported formats: {', '.join(sorted(supported_formats))}."
                ),
            },
            client_id,
        )
        return

    # ── Step 1: Decode base64 audio or accumulate chunked upload ─────────────
    try:
        chunk_bytes = base64.b64decode(audio_b64, validate=True)
    except Exception as e:
        logger.error(f"[WS] Base64 decode failed for {client_id}: {e}")
        await ws_manager.send_personal_message(
            {"type": "error", "error": "Invalid audio encoding. Expected base64."},
            client_id,
        )
        return

    # Chunked audio support: accumulate partial buffers until final segment arrives.
    chunked = (
        message.get("chunked", False)
        or message.get("chunk_index") is not None
        or message.get("end_of_stream") is False
    )
    if chunked:
        buffer = client_audio_buffers.setdefault(client_id, bytearray())
        buffer.extend(chunk_bytes)

        is_final = bool(
            message.get("end_of_stream") is True
            or (
                message.get("chunk_index") is not None
                and message.get("total_chunks") is not None
                and message["chunk_index"] == message["total_chunks"] - 1
            )
        )
        if not is_final:
            await ws_manager.send_personal_message(
                {"type": "status", "state": "receiving"},
                client_id,
            )
            return

        audio_bytes = bytes(client_audio_buffers.pop(client_id, bytearray()))
    else:
        audio_bytes = chunk_bytes

    suffix = f".{audio_format}"

    # ── Step 2: Transcribe audio ──────────────────────────────────────────────
    await ws_manager.send_personal_message(
        {"type": "status", "state": "transcribing"},
        client_id
    )
    transcription = stt_handler.transcribe_audio_bytes(audio_bytes, suffix=suffix)

    if transcription is None:
        logger.error(f"[WS] Transcription failed for {client_id}")
        await ws_manager.send_personal_message(
            {"type": "error", "error": "Transcription failed. Please try again."},
            client_id
        )
        return

    # Send transcription to client immediately (for live transcript display)
    await ws_manager.send_personal_message(
        {"type": "transcription_result", "text": transcription},
        client_id
    )

    # ── Step 3: Wake word check ───────────────────────────────────────────────
    if not wake_word_detector.check_text_for_wake_word(transcription):
        logger.info(f"[WS] Wake word not detected for {client_id} — ignoring audio.")
        await ws_manager.send_personal_message(
            {"type": "status", "state": "idle"},
            client_id
        )
        return

    query = wake_word_detector.strip_wake_word(transcription)
    logger.info(f"[WS] Wake word detected for {client_id}. Query: '{query}'")

    # ── Step 4: Gemini AI processing ─────────────────────────────────────────
    await ws_manager.send_personal_message(
        {"type": "status", "state": "processing"},
        client_id
    )

    # Fetch conversation history and persist user voice message
    db = SessionLocal()
    history = []
    try:
        history = get_conversation_history(db, session_id, limit=15)
        save_conversation_message(
            db=db,
            user_id=user_id,
            session_id=session_id,
            role="user",
            content=query,
            input_type="voice"
        )
    except Exception as db_err:
        logger.error(f"[WS] DB error saving voice message for {client_id}: {db_err}")
    finally:
        db.close()

    # Semantic memory retrieval
    memories = []
    try:
        memories = memory_handler.retrieve_relevant_memories(
            query=query,
            limit=3,
            threshold=1.2
        )
    except Exception as mem_err:
        logger.error(f"[WS] ChromaDB retrieval error for {client_id}: {mem_err}")

    start_time = time.time()
    ai_result = await gemini_handler.generate_response(
        prompt=query,
        history=history,
        memories=memories
    )
    duration_ms = int((time.time() - start_time) * 1000)
    ai_text = ai_result["text"]
    tool_calls = ai_result.get("tool_calls", [])

    # Persist assistant response
    db = SessionLocal()
    try:
        save_conversation_message(
            db=db,
            user_id=user_id,
            session_id=session_id,
            role="assistant",
            content=ai_text,
            input_type="voice",
            tool_used=tool_calls[0]["name"] if tool_calls else None,
            processing_ms=duration_ms
        )
    except Exception as db_err:
        logger.error(f"[WS] DB error saving assistant response for {client_id}: {db_err}")
    finally:
        db.close()

    # Store exchange in ChromaDB memory
    try:
        memory_handler.store_conversation_memory(
            session_id=session_id,
            prompt=query,
            response=ai_text
        )
    except Exception as mem_err:
        logger.error(f"[WS] ChromaDB storage error for {client_id}: {mem_err}")

    # ── Step 5: TTS synthesis ─────────────────────────────────────────────────
    await ws_manager.send_personal_message(
        {"type": "status", "state": "synthesizing"},
        client_id
    )
    audio_filename = await tts_handler.synthesize_speech(ai_text)

    # ── Step 6: Send response to client ──────────────────────────────────────
    if audio_filename is None:
        # TTS failed — still deliver the text response (graceful degradation)
        logger.warning(f"[WS] TTS synthesis failed for {client_id}; sending text-only response.")
        await ws_manager.send_personal_message(
            {
                "type": "audio_response",
                "text": ai_text,
                "audio_url": None,
                "tool_calls": tool_calls,
                "error": "TTS synthesis failed.",
            },
            client_id
        )
    else:
        audio_url = f"/static/audio/{audio_filename}"
        await ws_manager.send_personal_message(
            {
                "type": "audio_response",
                "text": ai_text,
                "audio_url": audio_url,
                "tool_calls": tool_calls,
            },
            client_id
        )

    await ws_manager.send_personal_message(
        {"type": "status", "state": "idle"},
        client_id
    )


@router.websocket("/ws/jarvis")
async def websocket_endpoint(websocket: WebSocket):
    """
    Bidirectional WebSocket endpoint for JARVIS assistant.
    Generates a unique client ID per connection, handles message loops,
    and runs clean exit/cleanup on socket closing.
    """
    client_id = f"client_{uuid.uuid4().hex[:8]}"
    await ws_manager.connect(websocket, client_id)

    # Establish user context for session
    db = SessionLocal()
    try:
        user = get_or_create_default_user(db)
        user_id = user.id
    except Exception as e:
        logger.error(f"[WS] Error bootstrapping user context: {e}")
        user_id = "default_user_id"
    finally:
        db.close()

    try:
        # Send initial status
        await ws_manager.send_personal_message(
            {"type": "status", "state": "idle", "client_id": client_id},
            client_id
        )

        while True:
            # Wait for message from browser client
            data = await websocket.receive_text()
            try:
                message = json.loads(data)
            except json.JSONDecodeError:
                logger.warning(f"[WS] Received invalid JSON from {client_id}")
                await ws_manager.send_personal_message(
                    {"type": "error", "message": "Invalid JSON payload format."},
                    client_id
                )
                continue

            msg_type = message.get("type")
            if not msg_type:
                logger.warning(f"[WS] Missing type in payload from {client_id}")
                await ws_manager.send_personal_message(
                    {"type": "error", "message": "Missing required field: 'type'"},
                    client_id
                )
                continue

            logger.debug(f"[WS] Client {client_id} sent type: {msg_type}")

            # ── Message Router Dispatch ───────────────────────────────────────
            if msg_type == "ping":
                # Heartbeat exchange
                await ws_manager.send_personal_message({"type": "pong"}, client_id)

            elif msg_type == "text_message":
                content = message.get("content", "")
                session_id = message.get("session_id", "default")
                logger.info(f"[WS] Text message from {client_id}: {content}")

                # Update state to processing
                await ws_manager.send_personal_message(
                    {"type": "status", "state": "processing"},
                    client_id
                )

                # Fetch history and log user's input message
                db = SessionLocal()
                history = []
                try:
                    history = get_conversation_history(db, session_id, limit=15)
                    save_conversation_message(
                        db=db,
                        user_id=user_id,
                        session_id=session_id,
                        role="user",
                        content=content,
                        input_type="text"
                    )
                except Exception as db_err:
                    logger.error(f"[WS] Database log error for user request: {db_err}")
                finally:
                    db.close()

                # Semantic search in ChromaDB vector DB
                memories = []
                try:
                    memories = memory_handler.retrieve_relevant_memories(
                        query=content,
                        limit=3,
                        threshold=1.2
                    )
                except Exception as mem_err:
                    logger.error(f"[WS] ChromaDB retrieval error: {mem_err}")

                # Call Gemini Brain
                start_time = time.time()
                ai_result = await gemini_handler.generate_response(
                    prompt=content,
                    history=history,
                    memories=memories
                )
                duration_ms = int((time.time() - start_time) * 1000)

                ai_text = ai_result["text"]
                tool_calls = ai_result.get("tool_calls", [])

                # Log assistant's response to database
                db = SessionLocal()
                try:
                    save_conversation_message(
                        db=db,
                        user_id=user_id,
                        session_id=session_id,
                        role="assistant",
                        content=ai_text,
                        input_type="text",
                        tool_used=tool_calls[0]["name"] if tool_calls else None,
                        processing_ms=duration_ms
                    )
                except Exception as db_err:
                    logger.error(f"[WS] Database log error for assistant response: {db_err}")
                finally:
                    db.close()

                # Save exchange to ChromaDB vector store for long-term memory
                try:
                    memory_handler.store_conversation_memory(
                        session_id=session_id,
                        prompt=content,
                        response=ai_text
                    )
                except Exception as mem_err:
                    logger.error(f"[WS] ChromaDB storage error: {mem_err}")

                # Send response to browser
                response_payload = {
                    "type": "ai_response",
                    "text": ai_text,
                    "audio_url": None,  # Text messages don't synthesize audio
                    "session_id": session_id,
                    "tool_calls": tool_calls
                }
                await ws_manager.send_personal_message(response_payload, client_id)

                # Reset state to idle
                await ws_manager.send_personal_message(
                    {"type": "status", "state": "idle"},
                    client_id
                )

            elif msg_type == "audio_input":
                # Full audio pipeline: STT → wake word → Gemini → TTS
                logger.info(f"[WS] Audio input received from {client_id}")
                await _handle_audio_input(message, client_id, user_id)

            elif msg_type == "voice_chunk":
                # Backward-compatible alias for audio_input
                logger.debug(f"[WS] voice_chunk received from {client_id} (forwarding to audio pipeline)")
                await _handle_audio_input(message, client_id, user_id)

            else:
                logger.warning(f"[WS] Unsupported message type: {msg_type}")
                await ws_manager.send_personal_message(
                    {"type": "error", "message": f"Unsupported message type: {msg_type}"},
                    client_id
                )

    except WebSocketDisconnect:
        logger.info(f"[WS] Socket disconnect exception triggered for {client_id}")
    except Exception as e:
        logger.error(f"[WS] Unexpected error in socket loop for {client_id}: {e}", exc_info=True)
    finally:
        ws_manager.disconnect(client_id)
        client_audio_buffers.pop(client_id, None)
