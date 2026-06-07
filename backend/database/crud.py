"""
JARVIS Database CRUD Operations
==============================
Provides helper functions for reading and writing to the SQLite database.
Encapsulates all SQL transactions so that the rest of the application
can interact with models cleanly.
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime
from sqlalchemy.orm import Session
from backend.database.models import User, ConversationLog, Note, Task, Reminder

logger = logging.getLogger("jarvis.database.crud")


def get_or_create_default_user(db: Session) -> User:
    """
    Retrieves the default user profile, or creates it if it doesn't exist.
    Allows JARVIS to log conversations/notes before Auth (Milestone 8) is fully set up.
    """
    default_username = "tony_stark"
    user = db.query(User).filter(User.username == default_username).first()
    
    if not user:
        logger.info("[DB] Default user 'tony_stark' not found. Creating profile...")
        user = User(
            username=default_username,
            email="tony@starkindustries.com",
            hashed_password="mock_hashed_password",  # Scaffolding only
            display_name="Tony Stark",
            is_active=True
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        logger.info("[DB] Profile initialized.")
        
    return user


def get_conversation_history(db: Session, session_id: str, limit: int = 15) -> List[Dict[str, Any]]:
    """
    Fetches the last N messages in the conversation for session_id.
    Formats it ready for the Gemini context handler.
    """
    logs = (
        db.query(ConversationLog)
        .filter(ConversationLog.session_id == session_id)
        .order_by(ConversationLog.created_at.desc())
        .limit(limit)
        .all()
    )
    
    # Reverse to restore chronological order (asc)
    logs.reverse()
    
    return [
        {
            "role": log.role,
            "content": log.content
        }
        for log in logs
    ]


def save_conversation_message(
    db: Session,
    user_id: str,
    session_id: str,
    role: str,
    content: str,
    input_type: str = "text",
    tool_used: Optional[str] = None,
    processing_ms: Optional[int] = None
) -> ConversationLog:
    """
    Saves a single message entry (either user question or assistant answer) to the database logs.
    """
    log_entry = ConversationLog(
        user_id=user_id,
        session_id=session_id,
        role=role,
        content=content,
        input_type=input_type,
        tool_used=tool_used,
        processing_ms=processing_ms
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)
    return log_entry
