"""
JARVIS Database Models
=======================
SQLAlchemy ORM models defining every table in the database.

Design Decisions:
- All models inherit from a shared Base with created_at/updated_at timestamps
- UUIDs used as primary keys (better for distributed/production systems)
- Soft deletes via is_deleted flag (data is never truly lost)
- PostgreSQL-ready: SQLAlchemy handles dialect differences automatically
"""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# ── Base Model ───────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    """
    Shared base class for all database models.
    Automatically adds created_at and updated_at to every table.
    """
    pass


class TimestampMixin:
    """
    Mixin that adds audit timestamp columns to any model.
    server_default=func.now() means the DATABASE sets the value,
    not Python — this is more reliable and timezone-consistent.
    """
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


# ── User Model ───────────────────────────────────────────────────────────────

class User(Base, TimestampMixin):
    """
    Represents a JARVIS user account.
    In V1, this is a local account (no OAuth).
    Passwords are NEVER stored in plain text — only bcrypt hashes.
    """
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    username: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    display_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_login: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # Relationships — one user has many of everything
    sessions: Mapped[list["Session"]] = relationship("Session", back_populates="user", cascade="all, delete-orphan")
    conversations: Mapped[list["ConversationLog"]] = relationship("ConversationLog", back_populates="user")
    notes: Mapped[list["Note"]] = relationship("Note", back_populates="user", cascade="all, delete-orphan")
    tasks: Mapped[list["Task"]] = relationship("Task", back_populates="user", cascade="all, delete-orphan")
    reminders: Mapped[list["Reminder"]] = relationship("Reminder", back_populates="user", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<User id={self.id!r} username={self.username!r}>"


# ── Session Model ────────────────────────────────────────────────────────────

class Session(Base, TimestampMixin):
    """
    JWT session tracking table.
    Allows us to invalidate tokens server-side (logout, security breach).
    Each login creates a new Session row.
    """
    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    token_jti: Mapped[str] = mapped_column(String(36), unique=True, nullable=False)  # JWT ID claim
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    user_agent: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    user: Mapped["User"] = relationship("User", back_populates="sessions")

    def __repr__(self) -> str:
        return f"<Session id={self.id!r} user_id={self.user_id!r} active={self.is_active}>"


# ── Conversation Log Model ───────────────────────────────────────────────────

class ConversationLog(Base, TimestampMixin):
    """
    Stores every single message exchanged with JARVIS.
    These are the raw logs. ChromaDB stores the vector embeddings
    separately for semantic search.

    role: "user" | "assistant" | "system"
    """
    __tablename__ = "conversation_logs"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    session_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    role: Mapped[str] = mapped_column(String(20), nullable=False)           # "user" or "assistant"
    content: Mapped[str] = mapped_column(Text, nullable=False)              # The actual message text
    input_type: Mapped[str] = mapped_column(String(20), default="text")    # "text" or "voice"
    memory_ids: Mapped[Optional[str]] = mapped_column(Text, nullable=True) # Comma-separated ChromaDB IDs
    tool_used: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)  # e.g. "get_system_stats"
    processing_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # Response time tracking

    user: Mapped["User"] = relationship("User", back_populates="conversations")

    def __repr__(self) -> str:
        return f"<ConversationLog id={self.id!r} role={self.role!r}>"


# ── Note Model ───────────────────────────────────────────────────────────────

class Note(Base, TimestampMixin):
    """
    Simple note-taking. User can say "JARVIS, take a note: buy groceries"
    and it gets stored here.
    """
    __tablename__ = "notes"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    title: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tags: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)  # Comma-separated tags
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="notes")

    def __repr__(self) -> str:
        return f"<Note id={self.id!r} title={self.title!r}>"


# ── Task Model ───────────────────────────────────────────────────────────────

class Task(Base, TimestampMixin):
    """
    To-do list items. Can be created and updated via voice commands.
    priority: 1 (low) | 2 (medium) | 3 (high)
    status: "pending" | "in_progress" | "completed" | "cancelled"
    """
    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="pending", nullable=False)
    priority: Mapped[int] = mapped_column(Integer, default=2, nullable=False)
    due_date: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="tasks")

    def __repr__(self) -> str:
        return f"<Task id={self.id!r} title={self.title!r} status={self.status!r}>"


# ── Reminder Model ───────────────────────────────────────────────────────────

class Reminder(Base, TimestampMixin):
    """
    Scheduled reminders. JARVIS can alert the user at a specific time.
    is_triggered: True once the reminder has fired.
    """
    __tablename__ = "reminders"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    remind_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    is_triggered: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    user: Mapped["User"] = relationship("User", back_populates="reminders")

    def __repr__(self) -> str:
        return f"<Reminder id={self.id!r} title={self.title!r} at={self.remind_at}>"


# ── System Event Log ─────────────────────────────────────────────────────────

class SystemEvent(Base, TimestampMixin):
    """
    Audit log of system-level actions JARVIS took.
    e.g., "Opened Chrome", "Executed command: dir", "File created: notes.txt"
    Useful for debugging and showing the user what JARVIS did.
    """
    __tablename__ = "system_events"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    event_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON string for extra data
    success: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    def __repr__(self) -> str:
        return f"<SystemEvent type={self.event_type!r} success={self.success}>"
