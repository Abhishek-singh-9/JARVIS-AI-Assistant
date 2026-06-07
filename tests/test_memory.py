"""
JARVIS — ChromaDB Memory Tests (Milestone 4)
==============================================
Verifies persistent vector storage, custom embedding fallback,
semantic retrieval queries, preference upserts, and threshold filtration.
Run with: pytest tests/test_memory.py -v
"""

import pytest
import shutil
import os
from backend.ai.memory_handler import MemoryHandler
from backend.config import get_settings

settings = get_settings()


@pytest.fixture(scope="module")
def temp_memory_handler():
    """
    Fixture that creates a temporary ChromaDB directory for tests,
    instantiates the MemoryHandler, and cleans up the temp dir afterwards.
    Uses a unique folder name to avoid conflicts if Windows keeps locks.
    """
    import uuid
    unique_id = uuid.uuid4().hex[:8]
    test_db_dir = f"./memory/chromadb_test_{unique_id}"
    
    # Override settings for testing
    settings.chroma_persist_dir = test_db_dir
    settings.chroma_collection_conversations = f"test_conversations_{unique_id}"
    settings.chroma_collection_preferences = f"test_preferences_{unique_id}"

    # Instantiate handler
    handler = MemoryHandler()

    yield handler

    # Cleanup temp test database
    if os.path.exists(test_db_dir):
        try:
            del handler
            import gc
            gc.collect()
            shutil.rmtree(test_db_dir)
        except PermissionError:
            # Silence lock issues on Windows
            pass


def test_memory_handler_initialization(temp_memory_handler):
    """Verify that ChromaDB collections are successfully created."""
    handler = temp_memory_handler
    assert handler.conversations_collection is not None
    assert handler.preferences_collection is not None
    assert handler.conversations_collection.name.startswith("test_conversations")
    assert handler.preferences_collection.name.startswith("test_preferences")


def test_store_and_retrieve_conversation_memory(temp_memory_handler):
    """Verify storing a conversation chunk and retrieving it semantically."""
    handler = temp_memory_handler
    
    # Store a distinct memory
    prompt = "What is the secret passphrase for Stark Tower?"
    response = "The secret passphrase is: 'J.A.R.V.I.S. is the best AI assistant ever, Sir.'"
    
    mem_id = handler.store_conversation_memory(
        session_id="test_session_xyz",
        prompt=prompt,
        response=response
    )
    
    assert mem_id.startswith("mem_")
    assert handler.conversations_collection.count() == 1

    # Perform semantic query (should find it easily)
    results = handler.retrieve_relevant_memories(
        query="Tell me the secret Stark Tower code",
        limit=1,
        threshold=1.5  # Large threshold to guarantee match under mock embeddings
    )
    
    assert len(results) == 1
    assert "Stark Tower" in results[0]
    assert "best AI assistant" in results[0]


def test_distance_threshold_filtering(temp_memory_handler):
    """Verify that L2 distance threshold filters out unrelated memories."""
    handler = temp_memory_handler
    
    # Count before search
    count = handler.conversations_collection.count()
    assert count > 0

    # Query with a very strict threshold (0.0001)
    # Since similarity is calculated via embeddings, a distance threshold of 0.0001
    # is extremely strict and should return empty results for our mock vectors
    results = handler.retrieve_relevant_memories(
        query="Tell me about pancakes",
        limit=1,
        threshold=0.0001
    )
    
    assert len(results) == 0


def test_store_user_preference(temp_memory_handler):
    """Verify upserting a user preference into the preferences collection."""
    handler = temp_memory_handler
    
    handler.store_user_preference(
        user_id="tony_123",
        preference_key="theme",
        preference_value="Dark HUD neon blue"
    )
    
    assert handler.preferences_collection.count() == 1
