"""FastAPI service for the IT helpdesk assistant.
"""
import os
import json
import time
import uuid
import secrets
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, Field

from rag_core import RagEngine, TicketSummary

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("it_assistant.api")

SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", str(2 * 60 * 60)))  # 2 hours idle
MAX_MESSAGES_PER_SESSION = int(os.getenv("MAX_MESSAGES_PER_SESSION", "60"))
TICKETS_FILE = Path(os.getenv("TICKETS_FILE", "tickets.jsonl"))
API_KEY = os.getenv("API_KEY")  # optional: if set, clients must send X-API-Key

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(key: Optional[str] = Security(api_key_header)):
    if API_KEY and not secrets.compare_digest(key or "", API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


# conversation sessions (in memory)
class Session:
    def __init__(self, session_id: str):
        self.id = session_id
        self.last_active = time.time()
        self.messages: List[dict] = []       # {"role", "content", "sources"}
        self.total_added = 0                 # counts every message ever added
        self.ticket: Optional[dict] = None
        self.ticket_at = -1                  # total_added when the cached ticket was made
        self.lock = threading.Lock()         # serialises requests within one session

    def add(self, role: str, content: str, sources: Optional[List[str]] = None):
        self.messages.append({"role": role, "content": content, "sources": sources or []})
        self.total_added += 1
        if len(self.messages) > MAX_MESSAGES_PER_SESSION:
            self.messages = self.messages[-MAX_MESSAGES_PER_SESSION:]


class SessionStore:
    def __init__(self, ttl: int):
        self.ttl = ttl
        self._sessions: Dict[str, Session] = {}
        self._lock = threading.Lock()

    def _purge_locked(self):
        now = time.time()
        for sid in [k for k, s in self._sessions.items() if now - s.last_active > self.ttl]:
            del self._sessions[sid]

    def get(self, session_id: Optional[str]) -> Optional[Session]:
        with self._lock:
            self._purge_locked()
            session = self._sessions.get(session_id) if session_id else None
            if session:
                session.last_active = time.time()
            return session

    def create(self) -> Session:
        with self._lock:
            self._purge_locked()
            session = Session(uuid.uuid4().hex)
            self._sessions[session.id] = session
            return session


store = SessionStore(SESSION_TTL_SECONDS)
_tickets_lock = threading.Lock()


def save_ticket(record: dict):
    with _tickets_lock:
        with open(TICKETS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# request / response models
class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    session_id: Optional[str] = Field(
        default=None, description="Omit to start a new conversation; reuse the returned id to continue it."
    )


class AskResponse(BaseModel):
    session_id: str
    answer: str
    sources: List[str]
    suggest_ticket: bool = Field(description="True when the knowledge base had nothing relevant")


class TicketRequest(BaseModel):
    session_id: str
    user_name: Optional[str] = Field(default=None, max_length=100)
    contact: Optional[str] = Field(default=None, max_length=200, description="Email or phone")
    additional_notes: Optional[str] = Field(default=None, max_length=1000)


class ChatMessage(BaseModel):
    role: str
    content: str


class TicketResponse(BaseModel):
    ticket_id: str
    created_at: str
    session_id: str
    user_name: Optional[str] = None
    contact: Optional[str] = None
    additional_notes: Optional[str] = None
    summary: TicketSummary
    sources_consulted: List[str]
    message_count: int
    transcript: List[ChatMessage]


# app
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting IT assistant API...")
    app.state.engine = RagEngine()   # loads/builds the index once
    logger.info("Ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="IT Helpdesk Assistant API",
    description="RAG assistant for network and computer issues, with support-ticket summaries.",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    engine = getattr(app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Not ready yet.")
    return {"status": "ok", "indexed_chunks": engine.chunk_count}


# NOTE: Here we use plain `def` (not `async def`). The LLM calls block, and FastAPI
# runs sync endpoints in a thread pool so one slow request doesn't freeze the whole server.
@app.post("/ask", response_model=AskResponse, dependencies=[Depends(verify_api_key)])
def ask(req: AskRequest):
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query is empty.")

    # unknown or expired ids get a fresh session; the new id is returned to the client
    session = store.get(req.session_id) or store.create()

    with session.lock:
        try:
            result = app.state.engine.ask(query, session.messages)
        except Exception:
            logger.exception("ask failed")
            raise HTTPException(status_code=502, detail="The assistant failed to generate an answer. Please try again.")
        session.add("user", query)
        session.add("assistant", result["answer"], result["sources"])

    return AskResponse(
        session_id=session.id,
        answer=result["answer"],
        sources=result["sources"],
        suggest_ticket=not result["grounded"],
    )


@app.post("/ticket", response_model=TicketResponse, dependencies=[Depends(verify_api_key)])
def create_ticket(req: TicketRequest):
    session = store.get(req.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Conversation not found or expired.")

    with session.lock:
        if not session.messages:
            raise HTTPException(status_code=400, detail="This conversation is empty; nothing to summarise.")

        # clicking twice without new messages returns the same ticket instead of a duplicate
        if session.ticket and session.ticket_at == session.total_added:
            return session.ticket

        sources = sorted({s for m in session.messages for s in m["sources"]})
        try:
            summary = app.state.engine.summarize_ticket(session.messages, sources)
        except Exception:
            logger.exception("ticket summary failed")
            raise HTTPException(status_code=502, detail="Could not generate the ticket summary. Please try again.")

        now = datetime.now(timezone.utc)
        record = {
            "ticket_id": f"IT-{now:%Y%m%d}-{uuid.uuid4().hex[:6].upper()}",
            "created_at": now.isoformat(),
            "session_id": session.id,
            "user_name": req.user_name,
            "contact": req.contact,
            "additional_notes": req.additional_notes,
            "summary": summary.model_dump(),
            "sources_consulted": sources,
            "message_count": len(session.messages),
            "transcript": [{"role": m["role"], "content": m["content"]} for m in session.messages],
        }
        save_ticket(record)
        session.ticket = record
        session.ticket_at = session.total_added
        logger.info("Created ticket %s for session %s", record["ticket_id"], session.id)
        return record
