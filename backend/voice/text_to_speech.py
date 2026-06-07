"""
JARVIS Text-to-Speech (TTS) Subsystem
======================================
Synthesizes speech asynchronously using Edge-TTS (Microsoft Neural voices).

Design Decisions:
- Edge-TTS: Free, requires no API key, and provides premium neural voices.
- British Accent: Default set to 'en-GB-RyanNeural' for the JARVIS accent.
- Disk Cache: Saves speech responses as temporary MP3 files in './audio_cache'.
- Auto Cleanup: Limits the size of the cache directory to prevent disk bloating.
  Threshold: 50 files triggers cleanup; 40 most recent files are retained.
"""

import os
import uuid
import time
import logging
import asyncio
from pathlib import Path
from typing import Optional

try:
    import edge_tts
    HAS_EDGE_TTS = True
except Exception:
    edge_tts = None  # type: ignore
    HAS_EDGE_TTS = False

from backend.config import get_settings

logger = logging.getLogger("jarvis.voice.tts")
settings = get_settings()


class TextToSpeech:
    """
    Handles synthesis of assistant response text into audio format.
    """

    def __init__(self) -> None:
        self.voice = settings.tts_voice
        self.rate = settings.tts_rate
        self.pitch = settings.tts_pitch
        self.output_dir = Path(settings.audio_output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"[TTS] Subsystem initialized. Output dir: {self.output_dir}")

    def _cleanup_old_cache(self, max_files: int = 50) -> None:
        """
        Removes oldest generated audio files if the cache exceeds max_files.
        When cleanup is triggered, the 40 most recent files are always retained.
        Prevents JARVIS from consuming unnecessary local disk space.

        Args:
            max_files: Number of files that triggers cleanup (default: 50).
        """
        try:
            files = sorted(
                self.output_dir.glob("*.mp3"),
                key=os.path.getmtime
            )
            if len(files) > max_files:
                # Keep the 40 most recent; delete everything before the last 40
                files_to_delete = files[:-40]
                for f in files_to_delete:
                    os.remove(f)
                logger.info(f"[TTS] Cache cleanup: Deleted {len(files_to_delete)} old audio files.")
        except Exception as e:
            logger.error(f"[TTS] Error cleaning up cache: {e}")

    async def synthesize_speech(self, text: str) -> Optional[str]:
        """
        Synthesizes text into a neural speech MP3 file.
        Returns the filename (e.g. 'speech_abc123.mp3') if successful, or None.

        - Empty/whitespace-only text returns None without attempting synthesis.
        - Markdown characters (* and _) are stripped before synthesis.
        - Triggers cache cleanup after each successful synthesis.
        """
        if not text or not text.strip():
            return None

        # Strip markdown formatting characters before synthesis
        clean_text = text.replace("*", "").replace("_", "").strip()
        filename = f"speech_{uuid.uuid4().hex[:12]}.mp3"
        output_filepath = self.output_dir / filename

        try:
            if not HAS_EDGE_TTS:
                logger.warning("[TTS] edge-tts not installed; skipping synthesis.")
                return None

            # Configure Edge-TTS communicator
            communicate = edge_tts.Communicate(
                text=clean_text,
                voice=self.voice,
                rate=self.rate,
                pitch=self.pitch
            )

            # Save file asynchronously with timing instrumentation
            start = time.time()
            await communicate.save(str(output_filepath))
            elapsed = time.time() - start
            logger.info(f"[TTS] Speech synthesized: {filename} ({len(clean_text)} chars)")
            logger.debug(f"[TTS] Synthesis took {elapsed:.2f}s")

            # Trigger cache cleanup (non-blocking — threshold is 50 files)
            self._cleanup_old_cache(max_files=50)

            return filename
        except Exception as e:
            logger.error(f"[TTS] Speech synthesis failed: {e}", exc_info=True)
            return None


# Singleton TTS handler
tts_handler = TextToSpeech()
