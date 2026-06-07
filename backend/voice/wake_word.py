"""
JARVIS Wake Word Detection Subsystem
=====================================
Updated wake words to be more flexible.
Now accepts: jarvis, hey jarvis, ok jarvis, 
             yo jarvis, jarvis please
"""

import logging
from backend.config import get_settings

logger = logging.getLogger("jarvis.voice.wake_word")
settings = get_settings()


class WakeWordDetector:
    def __init__(self) -> None:
        # Multiple wake word variations
        self.wake_words = [
            "jarvis",
            "hey jarvis",
            "ok jarvis",
            "okay jarvis",
            "yo jarvis",
            "jarvis please",
            "hello jarvis",
            "hi jarvis",
        ]
        logger.info(f"[WakeWord] Detector initialized with {len(self.wake_words)} triggers.")

    def check_text_for_wake_word(self, text: str) -> bool:
        """
        Checks if any wake word variation exists in transcribed text.
        """
        if not text:
            return False

        clean_text = text.lower().strip()

        for wake_word in self.wake_words:
            if wake_word in clean_text:
                logger.info(f"[WakeWord] Trigger detected: '{wake_word}' in '{text}'")
                return True

        return False

    def strip_wake_word(self, text: str) -> str:
        """
        Removes wake word from beginning of text.
        Example: "Jarvis what time is it" -> "what time is it"
        """
        if not text:
            return ""

        clean_text = text.lower().strip()

        # Sort by length so longer phrases matched first
        sorted_wake_words = sorted(
            self.wake_words,
            key=len,
            reverse=True
        )

        for wake_word in sorted_wake_words:
            if clean_text.startswith(wake_word):
                stripped = text[len(wake_word):].strip()
                if stripped.startswith(",") or stripped.startswith(":"):
                    stripped = stripped[1:].strip()
                return stripped

        return text


# Singleton Wake Word Detector
wake_word_detector = WakeWordDetector()