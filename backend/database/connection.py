"""
JARVIS Database Connection
===========================
Manages the SQLAlchemy engine, session factory, and startup initialization.

Key concepts:
- Engine: The low-level connection to the database file/server
- SessionLocal: A factory that creates individual DB sessions per request
- get_db(): FastAPI dependency that yields a session and auto-closes it

This module is PostgreSQL-ready — just change DATABASE_URL in .env.
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from backend.config import get_settings
from backend.database.models import Base

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Engine Configuration ─────────────────────────────────────────────────────

def _build_engine():
    """
    Creates the SQLAlchemy engine with database-appropriate settings.

    SQLite needs connect_args={"check_same_thread": False} because
    FastAPI runs in multiple threads and SQLite is strict about this.
    PostgreSQL does not need this setting.
    """
    connect_args = {}

    if settings.database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        engine = create_engine(
            settings.database_url,
            connect_args=connect_args,
            echo=settings.debug,          # Logs every SQL query in debug mode
            pool_pre_ping=True,           # Validates connection before use
        )
        # Enable WAL mode for SQLite — dramatically improves concurrent reads
        @event.listens_for(engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")    # Enforce FK constraints
            cursor.execute("PRAGMA synchronous=NORMAL") # Balance safety/speed
            cursor.close()

    else:
        # PostgreSQL / other databases
        engine = create_engine(
            settings.database_url,
            echo=settings.debug,
            pool_pre_ping=True,
            pool_size=10,                 # Connection pool for production
            max_overflow=20,
        )

    return engine


# Module-level singletons
engine = _build_engine()

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,   # We control transactions manually
    autoflush=False,    # Prevents unexpected DB writes mid-request
    expire_on_commit=False,  # Don't expire objects after commit (safer for async)
)


# ── Database Initialization ───────────────────────────────────────────────────

def init_db() -> None:
    """
    Creates all database tables if they don't already exist.
    This is called once when the FastAPI app starts up.

    In production you'd use Alembic migrations instead,
    but create_all() is perfect for development.
    """
    logger.info("Initializing database tables...")
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("[OK] Database tables ready.")
    except Exception as e:
        logger.error(f"[FAIL] Database initialization failed: {e}")
        raise


def check_db_connection() -> bool:
    """
    Performs a simple connectivity check.
    Used by the /health endpoint to report DB status.
    Returns True if the database is reachable, False otherwise.
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        return False


# ── FastAPI Dependency ────────────────────────────────────────────────────────

def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency that provides a database session per request.

    The 'yield' pattern (dependency with cleanup) ensures the session
    is ALWAYS closed after the request, even if an exception occurs.

    Usage in any route:
        from backend.database.connection import get_db
        from sqlalchemy.orm import Session

        @app.get("/example")
        def my_route(db: Session = Depends(get_db)):
            users = db.query(User).all()
            return users
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()     # Auto-commit if no exception was raised
    except Exception:
        db.rollback()   # Auto-rollback on any error
        raise
    finally:
        db.close()      # ALWAYS close — prevents connection leaks
