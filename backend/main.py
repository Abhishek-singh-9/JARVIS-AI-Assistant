"""
JARVIS — Main FastAPI Application
===================================
This is the entry point of the entire backend.
It wires together all subsystems: database, AI, voice, monitoring, auth.

Startup sequence:
  1. Load .env settings
  2. Configure logging
  3. Initialize database tables
  4. Create necessary directories (audio cache, logs)
  5. Start FastAPI with all routers mounted
  6. Begin background tasks (system stats broadcast)

Run with:
    uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
"""

import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from rich.console import Console
from rich.logging import RichHandler

from backend.config import get_settings
from backend.database.connection import check_db_connection, init_db
from backend.voice.speech_to_text import stt_handler
from backend.voice.text_to_speech import tts_handler

# ── Settings ─────────────────────────────────────────────────────────────────

settings = get_settings()

# ── Logging Setup ─────────────────────────────────────────────────────────────
# Using 'rich' for beautiful, colored terminal output.
# In production, logs also write to a file.

def setup_logging() -> None:
    """
    Configure the Python logging system.
    - Development: Colorful Rich output in the terminal
    - All environments: Write to log file for debugging
    """
    log_dir = Path(settings.log_file).parent
    log_dir.mkdir(parents=True, exist_ok=True)

    handlers: list[logging.Handler] = [
        RichHandler(
            rich_tracebacks=True,
            show_path=False,
            markup=True,
        )
    ]

    # Also write to file
    file_handler = logging.FileHandler(settings.log_file, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    handlers.append(file_handler)

    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        handlers=handlers,
        force=True,
    )

    # Silence noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


setup_logging()
logger = logging.getLogger("jarvis")
console = Console()


# ── Directory Bootstrap ───────────────────────────────────────────────────────

def create_required_directories() -> None:
    """
    Ensure all directories JARVIS needs exist at startup.
    Using exist_ok=True means no error if they already exist.
    """
    dirs = [
        settings.audio_output_dir,
        settings.chroma_persist_dir,
        Path(settings.log_file).parent,
        "memory/chromadb",
    ]
    for directory in dirs:
        Path(directory).mkdir(parents=True, exist_ok=True)
    logger.info("[OK] Required directories verified.")


# ── App Lifespan ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.
    Code BEFORE yield runs at startup.
    Code AFTER yield runs at shutdown.

    This replaces the deprecated @app.on_event("startup") pattern.
    """
    # ── STARTUP ──────────────────────────────────────────────
    console.print("\n")
    console.print("=" * 60, style="bold cyan")
    console.print("   J.A.R.V.I.S -- Initializing Systems...", style="bold cyan")
    console.print("   Just A Rather Very Intelligent System", style="dim cyan")
    console.print(f"   Version: {settings.app_version} | Env: {settings.app_env.upper()}", style="dim")
    console.print("=" * 60, style="bold cyan")
    console.print("\n")

    logger.info("[BOOT] JARVIS startup sequence initiated.")

    # Create directories
    create_required_directories()

    # Initialize database
    logger.info("[DB] Initializing database...")
    init_db()

    # Verify DB connection
    if check_db_connection():
        logger.info("[OK] Database connection verified.")
    else:
        logger.critical("[FAIL] Database connection FAILED. Check DATABASE_URL in .env")
        sys.exit(1)

    # Check Gemini API key
    if not settings.gemini_api_key or settings.gemini_api_key == "your-gemini-api-key-here":
        logger.warning(
            "[WARN] GEMINI_API_KEY not set. AI features will not work. "
            "Get your key at: https://aistudio.google.com/app/apikey"
        )
    else:
        logger.info("[OK] Gemini API key detected.")

    console.print("[bold green]>> All systems online. JARVIS is ready.[/bold green]\n")
    console.print(f"[cyan]>> API Docs:[/cyan]   http://{settings.host}:{settings.port}/docs")
    console.print(f"[cyan]>> WebSocket:[/cyan]  ws://{settings.host}:{settings.port}/ws/jarvis")
    console.print(f"[cyan]>> Health:[/cyan]     http://{settings.host}:{settings.port}/health\n")

    yield  # ← App runs here

    # ── SHUTDOWN ─────────────────────────────────────────────
    logger.info("[STOP] JARVIS shutdown sequence initiated.")
    console.print("\n[bold red]JARVIS systems offline.[/bold red]\n")


# ── FastAPI App Instance ──────────────────────────────────────────────────────

app = FastAPI(
    title="J.A.R.V.I.S API",
    description=(
        "Just A Rather Very Intelligent System — "
        "AI Voice Assistant Backend. Built with FastAPI, Gemini, ChromaDB."
    ),
    version=settings.app_version,
    docs_url="/docs",           # Swagger UI at /docs
    redoc_url="/redoc",         # ReDoc at /redoc
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# ── Mount WebSocket Router ───────────────────────────────────────────────────
from backend.websocket.routes import router as websocket_router
app.include_router(websocket_router)


# ── Middleware ────────────────────────────────────────────────────────────────

# CORS — allows the frontend (served at the same host) to call the API.
# In production, replace with your actual domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Logging Middleware ────────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    Logs every incoming HTTP request with method, path, and response time.
    Skips logging for static file requests to reduce noise.
    """
    start_time = datetime.now()
    response = await call_next(request)
    duration_ms = (datetime.now() - start_time).total_seconds() * 1000

    # Skip logging for static files and favicon
    if not request.url.path.startswith("/static"):
        logger.debug(
            f"{request.method} {request.url.path} "
            f"→ {response.status_code} ({duration_ms:.1f}ms)"
        )
    return response


# ── Global Exception Handler ──────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Catches any unhandled exception and returns a clean JSON response
    instead of crashing. This prevents the API from leaking stack traces
    to the client (a security risk).
    """
    logger.error(f"Unhandled exception on {request.method} {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.debug else "Something went wrong. Check server logs.",
            "path": str(request.url.path),
        },
    )


# ── Health Check Endpoint ─────────────────────────────────────────────────────

@app.get("/health", tags=["System"], summary="Health Check")
async def health_check():
    """
    Health check endpoint used by Docker, load balancers, and monitoring tools.
    Returns the status of all critical subsystems.

    A response of {"status": "online"} means everything is working.
    """
    db_ok = check_db_connection()
    gemini_configured = bool(
        settings.gemini_api_key and settings.gemini_api_key != "your-gemini-api-key-here"
    )

    # Real-time voice subsystem status — inspect actual loaded state
    stt_status = "online" if stt_handler.whisper_model is not None else "fallback"
    try:
        import edge_tts  # noqa: F401
        tts_status = "online"
    except ImportError:
        tts_status = "unavailable"

    overall_status = "online" if db_ok else "degraded"

    return {
        "status": overall_status,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "version": settings.app_version,
        "environment": settings.app_env,
        "subsystems": {
            "database": "online" if db_ok else "offline",
            "gemini_ai": "configured" if gemini_configured else "not_configured",
            "voice_stt": stt_status,
            "voice_tts": tts_status,
            "memory": "ready",
        },
    }


@app.get("/", tags=["System"], summary="Root")
async def root():
    """Root endpoint — confirms the API is running."""
    return {
        "message": "J.A.R.V.I.S systems online.",
        "docs": "/docs",
        "health": "/health",
        "websocket": "/ws/jarvis",
    }


# ── Static Files (Frontend) ───────────────────────────────────────────────────
# The frontend HTML/CSS/JS files are served from the /frontend directory.
# In production, you'd use a dedicated web server (Nginx) for this.

frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    # Mount audio cache FIRST — more specific path must precede the broader /static mount
    app.mount("/static/audio", StaticFiles(directory=str(settings.audio_output_dir)), name="audio")
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")
    logger.info(f"[OK] Frontend static files mounted from: {frontend_path}")
else:
    # Still mount audio cache even if frontend isn't built yet
    app.mount("/static/audio", StaticFiles(directory=str(settings.audio_output_dir)), name="audio")
    logger.info("[INFO] Frontend directory not found yet -- will be created in Milestone 10.")


# ── Dev Server Entry Point ────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Run directly with: python -m backend.main
    (uvicorn handles the ASGI serving)
    """
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,       # Hot-reload on file changes in dev
        log_level=settings.log_level.lower(),
        access_log=False,            # We handle access logging ourselves
    )
