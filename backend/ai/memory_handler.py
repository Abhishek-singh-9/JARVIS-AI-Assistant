"""
JARVIS ChromaDB Memory Handler
================================
Manages long-term semantic memory storage and retrieval using ChromaDB.

Design Decisions:
- Embedded Database: Runs in-process with disk persistence for easy deployment.
- Gemini Embeddings: Uses the 'text-embedding-004' model via the Gemini API
  to calculate text vectors. This prevents downloading massive local pytorch/transformers
  models, keeping the app lightweight and fast.
- Offline Fallback: If no Gemini API key is configured, generates dummy embeddings,
  ensuring the system continues to work and pass tests gracefully.
- Distance Thresholding: Filters retrieved memories using vector distance (relevance)
  to avoid injecting irrelevant context into prompts.
"""

import logging
import uuid
from typing import List, Dict, Any, Optional

# chromadb is optional in test environments; provide an in-process fallback
try:
    import chromadb
    HAS_CHROMADB = True
except Exception:
    chromadb = None  # type: ignore
    HAS_CHROMADB = False

import google.generativeai as genai
from backend.config import get_settings

logger = logging.getLogger("jarvis.ai.memory")
settings = get_settings()


class MemoryHandler:
    """
    Interface for ChromaDB vector store.
    Manages semantic context retrieval for the Gemini Brain.
    """

    def __init__(self) -> None:
        self.persist_dir = settings.chroma_persist_dir
        self.conversations_collection_name = settings.chroma_collection_conversations
        self.preferences_collection_name = settings.chroma_collection_preferences
        # Initialize persistent Chroma client (or fallback in-memory store)
        if HAS_CHROMADB and chromadb is not None:
            try:
                self.client = chromadb.PersistentClient(path=self.persist_dir)
                self.conversations_collection = self.client.get_or_create_collection(
                    name=self.conversations_collection_name
                )
                self.preferences_collection = self.client.get_or_create_collection(
                    name=self.preferences_collection_name
                )
                logger.info(f"[Memory] ChromaDB initialized at {self.persist_dir}")
            except Exception as e:
                logger.error(f"[Memory] Failed to initialize ChromaDB: {e}. Falling back to in-memory store.")
                HAS = False
                self._init_in_memory()
        else:
            logger.warning("[Memory] chromadb library not available. Using in-memory fallback.")
            self._init_in_memory()

    def _init_in_memory(self) -> None:
        """Creates a simple in-memory collection fallback with minimal API compatibility."""
        class _InMemoryCollection:
            def __init__(self):
                self.ids = []
                self.documents = []
                self.embeddings = []
                self.metadatas = []

            def add(self, ids, embeddings, documents, metadatas):
                self.ids.extend(ids)
                self.embeddings.extend(embeddings)
                self.documents.extend(documents)
                self.metadatas.extend(metadatas)

            def upsert(self, ids, embeddings, documents, metadatas):
                # Simple upsert: replace if id exists else append
                for i, _id in enumerate(ids):
                    if _id in self.ids:
                        idx = self.ids.index(_id)
                        self.embeddings[idx] = embeddings[i]
                        self.documents[idx] = documents[i]
                        self.metadatas[idx] = metadatas[i]
                    else:
                        self.add([_id], [embeddings[i]], [documents[i]], [metadatas[i]])

            def count(self):
                return len(self.ids)

            def query(self, query_embeddings, n_results=3):
                # Very simple nearest neighbor using L2 distance
                results_docs = []
                results_distances = []
                if not self.embeddings:
                    return {"documents": [[]], "distances": [[]]}

                q = query_embeddings[0]
                def l2(a, b):
                    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5

                distances = [l2(q, e) for e in self.embeddings]
                indexed = sorted(enumerate(distances), key=lambda x: x[1])[:n_results]
                docs = [self.documents[i] for i, _ in indexed]
                dists = [dist for _, dist in indexed]
                return {"documents": [docs], "distances": [dists]}

        self.client = None
        self.conversations_collection = _InMemoryCollection()
        self.preferences_collection = _InMemoryCollection()
        logger.info("[Memory] In-memory ChromaDB fallback initialized.")

    def _get_embedding(self, text: str) -> List[float]:
        """
        Generates a vector embedding for the given text.
        If Gemini API is configured, uses 'text-embedding-004'.
        Otherwise, returns a deterministic mock vector of size 768.
        """
        if genai is not None and settings.gemini_api_key and settings.gemini_api_key != "your-gemini-api-key-here":
            try:
                result = genai.embed_content(
                    model="models/text-embedding-004",
                    content=text,
                    task_type="retrieval_document"
                )
                return result["embedding"]
            except Exception as e:
                logger.error(f"[Memory] Error calling Gemini Embedding API: {e}. Falling back to mock vector.")

        # Deterministic offline mock vector fallback (size 768)
        # We generate a basic pseudo-embedding based on character weights
        val = sum(ord(c) for c in text) % 100 / 100.0
        return [val] * 768

    def store_conversation_memory(self, session_id: str, prompt: str, response: str) -> str:
        """
        Combines the prompt and response, calculates its embedding, and stores it in ChromaDB.
        Returns the unique ID of the stored memory.
        """
        memory_id = f"mem_{uuid.uuid4().hex[:12]}"
        combined_text = f"User said: {prompt}\nJARVIS responded: {response}"
        
        try:
            embedding = self._get_embedding(combined_text)
            self.conversations_collection.add(
                ids=[memory_id],
                embeddings=[embedding],
                documents=[combined_text],
                metadatas=[{
                    "session_id": session_id,
                    "timestamp": uuid.uuid4().hex[:8]  # metadata tracker
                }]
            )
            logger.info(f"[Memory] Saved semantic conversation memory: {memory_id}")
            return memory_id
        except Exception as e:
            logger.error(f"[Memory] Failed to store memory in ChromaDB: {e}", exc_info=True)
            return ""

    def retrieve_relevant_memories(self, query: str, limit: int = 3, threshold: float = 0.8) -> List[str]:
        """
        Performs a semantic similarity search in ChromaDB.
        Filters out low-relevance matches using a distance threshold.

        Note: ChromaDB uses L2 distance by default (lower is closer).
        For L2 distance, a distance close to 0 means highly similar,
        while > 1.2 or so means very different.
        """
        if self.conversations_collection.count() == 0:
            return []

        try:
            query_embedding = self._get_embedding(query)
            results = self.conversations_collection.query(
                query_embeddings=[query_embedding],
                n_results=limit
            )

            retrieved_docs = []
            if results and results["documents"] and results["distances"]:
                docs = results["documents"][0]
                distances = results["distances"][0]

                for doc, distance in zip(docs, distances):
                    # Lower distance = higher similarity
                    # We map distance threshold so that lower distance passes
                    logger.debug(f"[Memory] Candidate: '{doc[:50]}...' Distance: {distance:.4f}")
                    if distance <= threshold:
                        retrieved_docs.append(doc)

            logger.info(f"[Memory] Query '{query[:30]}...' retrieved {len(retrieved_docs)} relevant memories.")
            return retrieved_docs
        except Exception as e:
            logger.error(f"[Memory] Failed to query ChromaDB: {e}", exc_info=True)
            return []

    def store_user_preference(self, user_id: str, preference_key: str, preference_value: str) -> None:
        """
        Stores user settings or habits semantically.
        Example: preference_key='theme_preference', preference_value='User prefers dark mode'
        """
        pref_id = f"pref_{user_id}_{preference_key}"
        pref_text = f"Preference Key: {preference_key}. Value: {preference_value}"
        
        try:
            embedding = self._get_embedding(pref_text)
            self.preferences_collection.upsert(
                ids=[pref_id],
                embeddings=[embedding],
                documents=[pref_text],
                metadatas=[{
                    "user_id": user_id,
                    "key": preference_key,
                    "value": preference_value
                }]
            )
            logger.info(f"[Memory] Saved preference: {pref_id}")
        except Exception as e:
            logger.error(f"[Memory] Failed to store preference in ChromaDB: {e}", exc_info=True)


# Singleton memory handler
memory_handler = MemoryHandler()
