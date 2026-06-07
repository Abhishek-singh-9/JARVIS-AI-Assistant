"""
JARVIS — Gemini AI Tests (Milestone 3)
=======================================
Verifies the Gemini handler initialization, offline fallback mode,
history context parsing, and tool registration scaffolding.
Run with: pytest tests/test_ai.py -v
"""

import pytest
from backend.ai.gemini_handler import GeminiHandler


def test_gemini_handler_init():
    """Verify that GeminiHandler initializes with correct default properties."""
    handler = GeminiHandler()
    assert handler.model_name == "gemini-1.5-flash"
    assert "J.A.R.V.I.S." in handler.system_instruction
    assert isinstance(handler.tools, dict)
    assert isinstance(handler.gemini_tools_declaration, list)


def test_gemini_handler_offline_fallback():
    """
    Verify that if no valid API key is present, the handler falls back
    to offline mode and returns a sensible text response.
    """
    # Force settings with dummy key for testing fallback behavior
    handler = GeminiHandler()
    
    # We use an async test runner
    import asyncio
    
    async def run_test():
        response = await handler.generate_response(
            prompt="Hello JARVIS, are you online?",
            history=[],
            memories=[]
        )
        assert "text" in response
        assert "tool_calls" in response
        assert "OFFLINE MODE" in response["text"] or "CONNECTION TO THE AI CORE WAS INTERRUPTED" in response["text"]

    asyncio.run(run_test())


def test_gemini_handler_tool_registration():
    """
    Verify that tools can be registered into the registry
    along with their declarations.
    """
    handler = GeminiHandler()

    # Define a mock tool function
    def check_arc_reactor_status() -> str:
        """Returns the stability percentage of the arc reactor core."""
        return "100% stable, Sir."

    mock_schema = {
        "name": "check_arc_reactor_status",
        "description": "Checks the stability percentage of the arc reactor core.",
        "parameters": {"type": "OBJECT", "properties": {}}
    }

    # Register the tool
    handler.register_tool(check_arc_reactor_status, mock_schema)

    assert "check_arc_reactor_status" in handler.tools
    assert handler.tools["check_arc_reactor_status"] == check_arc_reactor_status
    assert mock_schema in handler.gemini_tools_declaration
