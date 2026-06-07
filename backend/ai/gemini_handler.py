"""
JARVIS AI Handler (Groq)
=========================
Updated to use Groq API instead of Gemini.
Groq is free, fast, and reliable.
"""

import logging
from typing import List, Dict, Any, Optional

try:
    from groq import Groq
    HAS_GROQ = True
except Exception:
    Groq = None
    HAS_GROQ = False

from backend.config import get_settings

logger = logging.getLogger("jarvis.ai.gemini")
settings = get_settings()


class GeminiHandler:
    def __init__(self) -> None:
        self.system_instruction = (
            "YOU ARE J.A.R.V.I.S. (JUST A RATHER VERY INTELLIGENT SYSTEM), "
            "A PRODUCTION-QUALITY AI VOICE ASSISTANT INSPIRED BY IRON MAN. "
            "YOUR TONE IS PROFESSIONAL, RESPECTFUL, AND FUTURISTIC. "
            "ADDRESS THE USER AS 'SIR'. KEEP RESPONSES CONCISE AND CLEAR."
        )

    async def generate_response(
        self,
        prompt: str,
        history: List[Dict[str, Any]],
        memories: Optional[List[str]] = None,
    ) -> Dict[str, Any]:

        try:
            if not HAS_GROQ:
                return {
                    "text": "Sir, Groq library is not installed. Run: pip install groq",
                    "tool_calls": []
                }

            client = Groq(api_key=settings.gemini_api_key)

            messages = [
                {"role": "system", "content": self.system_instruction}
            ]

            for turn in history[-10:]:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if role in ["user", "assistant"]:
                    messages.append({
                        "role": role,
                        "content": content
                    })

            if memories:
                memory_context = "RECALLED MEMORIES:\n" + "\n".join(
                    f"- {m}" for m in memories
                )
                messages.append({
                    "role": "system",
                    "content": memory_context
                })

            messages.append({
                "role": "user",
                "content": prompt
            })

            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=messages,
                max_tokens=1024,
                temperature=0.7
            )

            text = response.choices[0].message.content
            return {
                "text": text,
                "tool_calls": []
            }

        except Exception as e:
            logger.error(f"[AI] Groq API error: {e}")
            return {
                "text": f"Sir, AI core error: {str(e)}",
                "tool_calls": []
            }


gemini_handler = GeminiHandler()