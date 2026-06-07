"""
JARVIS — Voice Subsystem Tests (Milestone 5)
==============================================
Verifies Speech-to-Text transcribing, Text-to-Speech synthesis output,
and Wake Word detector keyword filters.

Includes property-based tests (using Hypothesis) for correctness properties.

Run with: pytest tests/test_voice.py -v
"""

import asyncio
import glob
import os
import tempfile
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from hypothesis import given, settings as hyp_settings
from hypothesis import strategies as st

from backend.config import get_settings
from backend.voice.speech_to_text import stt_handler
from backend.voice.text_to_speech import tts_handler
from backend.voice.wake_word import wake_word_detector

settings = get_settings()


# ── Existing Integration Tests ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_text_to_speech_synthesis():
    """Verify that Edge-TTS synthesizes text to a real MP3 file in the cache folder."""
    text = "Systems online, Sir. Testing vocal units."

    filename = await tts_handler.synthesize_speech(text)

    assert filename is not None
    assert filename.startswith("speech_")
    assert filename.endswith(".mp3")

    filepath = os.path.join(settings.audio_output_dir, filename)
    assert os.path.exists(filepath)
    assert os.path.getsize(filepath) > 0

    if os.path.exists(filepath):
        try:
            os.remove(filepath)
        except Exception:
            pass


def test_wake_word_check_and_strip():
    """Verify wake word triggers and prefix cleaning utilities."""
    phrase_trigger = "Hey JARVIS, what time is it?"
    phrase_no_trigger = "What time is it?"

    assert wake_word_detector.check_text_for_wake_word(phrase_trigger) is True
    assert wake_word_detector.check_text_for_wake_word(phrase_no_trigger) is False

    cleaned = wake_word_detector.strip_wake_word(phrase_trigger)
    assert cleaned == "what time is it?"


def test_speech_to_text_mock_fallback():
    """
    Verify that the STT handler returns a string even under mock fallback,
    preventing runtime errors if no real microphone files exist.
    """
    dummy_file = "dummy_audio.wav"
    with open(dummy_file, "w") as f:
        f.write("mock-wav-header-data")

    try:
        transcription = stt_handler.transcribe_audio_file(dummy_file)
        assert transcription is not None
        assert isinstance(transcription, str)
    finally:
        if os.path.exists(dummy_file):
            os.remove(dummy_file)


# ── Property-Based Tests ──────────────────────────────────────────────────────

# Feature: voice-system, Property 1: Temporary file cleanup invariant
@given(st.binary(min_size=1, max_size=4096))
@hyp_settings(max_examples=50)
def test_property_1_temp_file_cleanup(audio_bytes):
    """
    Property 1: For any audio bytes passed to transcribe_audio_bytes,
    after the call completes (success or failure), no jarvis_stt_* temp file
    SHALL remain in the system temp directory.
    Validates: Requirements 1.4, 10.3
    """
    # Feature: voice-system, Property 1: Temporary file cleanup invariant
    stt_handler.transcribe_audio_bytes(audio_bytes, suffix=".wav")

    temp_dir = tempfile.gettempdir()
    leftover = glob.glob(os.path.join(temp_dir, "jarvis_stt_*"))
    assert leftover == [], f"Temp files leaked: {leftover}"


# Feature: voice-system, Property 3: Cache cleanup bound invariant
@given(st.integers(min_value=51, max_value=120))
@hyp_settings(max_examples=30)
def test_property_3_cache_cleanup_bound(n_files):
    """
    Property 3: For any N > 50 files in the cache, after _cleanup_old_cache(max_files=50),
    exactly 40 files SHALL remain (the 40 most recent).
    Validates: Requirements 4.3, 4.5, 4.6
    """
    # Feature: voice-system, Property 3: Cache cleanup bound invariant
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create N empty stub mp3 files
        for i in range(n_files):
            stub = Path(tmp_dir) / f"speech_{uuid.uuid4().hex[:12]}.mp3"
            stub.touch()
            # Ensure distinct modification times
            os.utime(stub, (i, i))

        # Point tts_handler at our temp dir temporarily
        original_dir = tts_handler.output_dir
        tts_handler.output_dir = Path(tmp_dir)
        try:
            tts_handler._cleanup_old_cache(max_files=50)
        finally:
            tts_handler.output_dir = original_dir

        remaining = list(Path(tmp_dir).glob("*.mp3"))
        assert len(remaining) == 40, (
            f"Expected 40 files after cleanup of {n_files}, got {len(remaining)}"
        )


# Feature: voice-system, Property 4: TTS filename uniqueness
@given(st.integers(min_value=2, max_value=15))
@hyp_settings(max_examples=20)
def test_property_4_tts_filename_uniqueness(n):
    """
    Property 4: N sequential calls to synthesize_speech produce N distinct filenames.
    Validates: Requirements 3.10
    """
    # Feature: voice-system, Property 4: TTS filename uniqueness
    async def _run():
        filenames = []
        with tempfile.TemporaryDirectory() as tmp_dir:
            original_dir = tts_handler.output_dir
            tts_handler.output_dir = Path(tmp_dir)
            try:
                # Mock edge_tts to write empty files (no network call needed)
                async def fake_save(self, path):
                    Path(path).touch()

                with patch("edge_tts.Communicate.save", new=fake_save):
                    for _ in range(n):
                        fname = await tts_handler.synthesize_speech("test text")
                        if fname:
                            filenames.append(fname)
            finally:
                tts_handler.output_dir = original_dir
        return filenames

    filenames = asyncio.run(_run())
    assert len(filenames) == n, f"Expected {n} filenames, got {len(filenames)}"
    assert len(set(filenames)) == n, f"Duplicate filenames found: {filenames}"


# Feature: voice-system, Property 5: Wake word detection is case-insensitive
@given(
    st.text(
        alphabet="HhEeYy JjAaRrVvIiSs",
        min_size=4,
        max_size=20,
    )
)
@hyp_settings(max_examples=50)
def test_property_5_wake_word_case_insensitive(random_case):
    """
    Property 5: check_text_for_wake_word is case-insensitive for the wake word phrase.
    Validates: Requirements 5.2, 5.3, 5.4
    """
    # Feature: voice-system, Property 5: Wake word detection is case-insensitive
    wake = settings.wake_word  # "hey jarvis"

    # Build known-trigger text: wake word + query
    text = f"{wake} do something"
    result = wake_word_detector.check_text_for_wake_word(text)
    assert result is True, f"Should detect '{wake}' in '{text}'"

    # Also test uppercase variant
    upper_text = f"{wake.upper()} do something"
    result_upper = wake_word_detector.check_text_for_wake_word(upper_text)
    assert result_upper is True, f"Should detect uppercase '{wake.upper()}' in '{upper_text}'"


# Feature: voice-system, Property 6: Wake word absence returns False
@given(
    st.text(min_size=0, max_size=100).filter(
        lambda t: "hey jarvis" not in t.lower()
    )
)
@hyp_settings(max_examples=100)
def test_property_6_wake_word_absence_returns_false(text):
    """
    Property 6: Text without the wake word always returns False,
    including the empty string.
    Validates: Requirements 5.5, 5.6
    """
    # Feature: voice-system, Property 6: Wake word absence returns False
    result = wake_word_detector.check_text_for_wake_word(text)
    assert result is False, f"Expected False for text without wake word: '{text}'"


# Feature: voice-system, Property 7: Wake word strip round-trip
@given(st.text(min_size=1, max_size=80).filter(lambda q: q.strip()))
@hyp_settings(max_examples=100)
def test_property_7_wake_word_strip_round_trip(query):
    """
    Property 7: Stripping the wake word from "hey jarvis <query>" preserves the query.
    And strip_wake_word(query) returns query unchanged when no wake word prefix.
    Validates: Requirements 5.9, 5.10
    """
    # Feature: voice-system, Property 7: Wake word strip round-trip
    wake = settings.wake_word  # "hey jarvis"

    # Round-trip: prepend wake word, strip it, get query back
    combined = f"{wake} {query}"
    stripped = wake_word_detector.strip_wake_word(combined)
    # The stripped result should match the query (sans leading punctuation/whitespace)
    normalized_query = query.lstrip(", :").strip()
    assert stripped.lower() == normalized_query.lower(), (
        f"Round-trip failed: '{combined}' → stripped='{stripped}', expected='{normalized_query}'"
    )

    # Non-wake-word text should be returned unchanged
    if not query.lower().startswith(wake):
        unchanged = wake_word_detector.strip_wake_word(query)
        assert unchanged == query, (
            f"Expected unchanged return for non-wake-word text: '{query}'"
        )


# Feature: voice-system, Property 8: Empty/whitespace text returns None from TTS
@given(st.text(alphabet=" \t\n\r", max_size=20))
@hyp_settings(max_examples=50)
def test_property_8_empty_text_returns_none_from_tts(whitespace_text):
    """
    Property 8: synthesize_speech with whitespace-only or empty text returns None
    and creates no file on disk.
    Validates: Requirements 3.8
    """
    # Feature: voice-system, Property 8: Empty text returns None from TTS
    async def _run():
        with tempfile.TemporaryDirectory() as tmp_dir:
            original_dir = tts_handler.output_dir
            tts_handler.output_dir = Path(tmp_dir)
            try:
                result = await tts_handler.synthesize_speech(whitespace_text)
                files_created = list(Path(tmp_dir).glob("*.mp3"))
                return result, files_created
            finally:
                tts_handler.output_dir = original_dir

    result, files_created = asyncio.run(_run())
    assert result is None, f"Expected None for whitespace input '{repr(whitespace_text)}', got '{result}'"
    assert files_created == [], f"No file should be created for empty text, found: {files_created}"
