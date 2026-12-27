import os
import sys
import time
import uuid
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, Any, List, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from livekit import api as livekit_api
from livekit.api import RoomAgentDispatch, RoomConfiguration


ROOT_DIR = Path(__file__).resolve().parent

if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
MAX_RESUME_BYTES = int(os.getenv("MAX_RESUME_BYTES", str(5 * 1024 * 1024)))
_cors_env = os.getenv("CORS_ALLOW_ORIGINS", "").strip()
CORS_ALLOW_ORIGINS = (
    [origin.strip() for origin in _cors_env.split(",") if origin.strip()]
    if _cors_env
    else ["*"]
)

from backend.graph_agents import (
    compiled_graph,
    evaluation_node,
    run_interview_turn,
    InterviewState,
)
from backend.utils import extract_text_from_pdf, clean_resume_text, ResumeParsingError
from backend.database import init_db, get_db
from backend.models import InterviewSession


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Creates data/interview.db, ensures tables and additive columns exist.
    # Safe to call every startup.
    init_db()
    yield


app = FastAPI(
    title="Voice AI Mock Interviewer API",
    description="API for interview sessions, questions, transcript, and scorecards.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class StartInterviewRequest(BaseModel):
    resume_text: str
    jd_text: str
    experience_level: str
    round_type: str
    difficulty: str = "Medium"
    interview_duration_minutes: Literal[10, 20, 30] = 10


class AnswerRequest(BaseModel):
    room_name: str
    user_answer: str


class LiveKitTokenRequest(BaseModel):
    room_name: str
    participant_identity: str


class EvaluateRequest(BaseModel):
    room_name: str


class SessionUpdateRequest(BaseModel):
    room_name: str
    session_transcript: List[Dict[str, str]] = Field(default_factory=list)
    current_question_index: int = 0
    current_question: str = ""
    next_action: str = ""
    coverage_summary: str = ""
    is_complete: bool = False
    scorecard: Dict[str, Any] = Field(default_factory=dict)


def _get_session_or_404(db: Session, room_name: str) -> InterviewSession:
    session_row = db.query(InterviewSession).filter_by(room_name=room_name).first()
    if session_row is None:
        raise HTTPException(status_code=404, detail="Interview session not found.")
    return session_row


@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "Voice AI Mock Interviewer API",
    }


@app.post("/api/parse-resume")
async def parse_resume(file: UploadFile = File(...)):
    """
    Accepts an uploaded resume PDF and returns extracted plain text.

    The frontend calls this first, then passes the returned resume_text
    into /api/start-interview — start-interview itself only ever deals
    with plain text, never a file.
    """

    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported for resume upload.",
        )

    file_bytes = await file.read(MAX_RESUME_BYTES + 1)

    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(file_bytes) > MAX_RESUME_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded PDF exceeds the {MAX_RESUME_BYTES // (1024 * 1024)} MB limit.",
        )

    try:
        raw_text = extract_text_from_pdf(file_bytes)
    except ResumeParsingError as error:
        raise HTTPException(status_code=422, detail=str(error))

    resume_text = clean_resume_text(raw_text)

    return {
        "status": "success",
        "filename": filename,
        "resume_text": resume_text,
        "char_count": len(resume_text),
    }


@app.post("/api/get-livekit-token")
async def get_livekit_token(payload: LiveKitTokenRequest):
    """
    Generates a LiveKit access token for a specific participant to join a
    specific room. This is what app.py calls right after start-interview,
    to let the browser's JS voice widget actually connect.

    The token is a signed JWT built from LIVEKIT_API_KEY/SECRET — those
    never leave the server; only the resulting token goes to the browser.
    """

    if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
        raise HTTPException(
            status_code=500,
            detail=(
                "LIVEKIT_API_KEY / LIVEKIT_API_SECRET are missing from "
                "the server's .env file."
            ),
        )

    try:
        token = (
            livekit_api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
            .with_identity(payload.participant_identity)
            .with_name(payload.participant_identity)
            .with_grants(
                livekit_api.VideoGrants(
                    room_join=True,
                    room=payload.room_name,
                )
            )
            # CRITICAL: voice_pipeline.py's worker registers with
            # agent_name="mock-interviewer", which disables automatic
            # dispatch (LiveKit only auto-joins unnamed workers to new
            # rooms). Without this room_config, the browser connects to
            # an empty room and no agent ever joins — which looks exactly
            # like "the AI voice doesn't work" but is really "no agent
            # ever showed up."
            .with_room_config(
                RoomConfiguration(
                    agents=[
                        RoomAgentDispatch(
                            agent_name="mock-interviewer",
                            metadata=payload.room_name,
                        )
                    ]
                )
            )
            .to_jwt()
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not generate LiveKit token: {str(error)}",
        )

    return {"token": token}


@app.post("/api/start-interview")
async def start_interview(payload: StartInterviewRequest, db: Session = Depends(get_db)):
    """
    Analyzes resume and job description, creates the roadmap,
    and returns the first interview question. Persists the new session
    to SQLite so it survives server restarts.
    """

    if not payload.resume_text.strip():
        raise HTTPException(status_code=400, detail="resume_text cannot be empty.")

    if not payload.jd_text.strip():
        raise HTTPException(status_code=400, detail="jd_text cannot be empty.")

    try:
        room_name = f"interview-{uuid.uuid4().hex[:8]}"

        initial_state: InterviewState = {
            "resume_text": payload.resume_text.strip(),
            "jd_text": payload.jd_text.strip(),
            "experience_level": payload.experience_level,
            "round_type": payload.round_type,
            "difficulty": payload.difficulty,
            "interview_duration_minutes": payload.interview_duration_minutes,
            "interview_started_at": time.time(),
            "key_skills": [],
            "identified_gaps": [],
            "question_roadmap": [],
            "current_question_index": 0,
            "current_question": "",
            "next_action": "",
            "coverage_summary": "",
            "is_complete": False,
            "session_transcript": [],
            "scorecard": {},
        }

        processed_state = await asyncio.to_thread(compiled_graph.invoke, initial_state)

        first_question = processed_state.get("current_question", "")

        if first_question:
            processed_state["session_transcript"] = [
                {
                    "role": "interviewer",
                    "text": first_question,
                }
            ]

        session_row = InterviewSession(room_name=room_name)
        session_row.update_from_state_dict(processed_state)
        db.add(session_row)
        db.commit()

        return {
            "status": "success",
            "room_name": room_name,
            "state": processed_state,
        }

    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Interview initialization failed: {str(error)}",
        )


@app.get("/api/get-session-state/{room_name}")
async def get_session_state(room_name: str, db: Session = Depends(get_db)):
    """Return the current transcript, next question, and scorecard."""

    session_row = _get_session_or_404(db, room_name)
    return session_row.to_state_dict()


@app.post("/api/update-session")
async def update_session(payload: SessionUpdateRequest, db: Session = Depends(get_db)):
    """
    Called by the LiveKit voice worker (voice_pipeline.py) after every
    voice turn, to persist the LangGraph state it holds back into SQLite.
    """

    session_row = _get_session_or_404(db, payload.room_name)

    # Prevent a delayed worker turn from overwriting a session that was
    # already finalized (e.g. candidate clicked "End Interview" mid-turn).
    if session_row.is_complete:
        raise HTTPException(
            status_code=409,
            detail="Interview session is already complete.",
        )

    try:
        session_row.session_transcript = payload.session_transcript
        session_row.current_question_index = payload.current_question_index
        session_row.current_question = payload.current_question
        session_row.next_action = payload.next_action
        session_row.coverage_summary = payload.coverage_summary
        session_row.is_complete = payload.is_complete
        session_row.scorecard = payload.scorecard

        db.commit()
    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Could not update session state: {str(error)}",
        )

    return {"status": "success"}


@app.post("/api/submit-answer")
async def submit_answer(payload: AnswerRequest, db: Session = Depends(get_db)):
    """
    Receives the candidate's browser speech transcript.
    LangGraph decides to ask another question or finish the interview.
    """

    session_row = _get_session_or_404(db, payload.room_name)

    user_answer = payload.user_answer.strip()

    if not user_answer:
        raise HTTPException(
            status_code=400,
            detail="Candidate answer cannot be empty.",
        )

    try:
        current_state = session_row.to_state_dict()

        # run_interview_turn uses the LLM and is synchronous,
        # so run it outside FastAPI's async event loop.
        result = await asyncio.to_thread(
            run_interview_turn,
            current_state,
            user_answer,
        )

        current_state.update(result)
        session_row.update_from_state_dict(current_state)
        db.commit()

        return {
            "status": "success",
            "current_question": current_state.get("current_question", ""),
            "next_action": current_state.get("next_action", ""),
            "is_complete": current_state.get("is_complete", False),
            "session_transcript": current_state.get("session_transcript", []),
            "scorecard": current_state.get("scorecard", {}),
        }

    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Could not process candidate answer: {str(error)}",
        )


@app.post("/api/evaluate-interview")
async def evaluate_interview(payload: EvaluateRequest, db: Session = Depends(get_db)):
    """
    Ends the interview manually and generates a scorecard.
    The scorecard is persisted, so /api/scorecard/{room_name} can retrieve
    it later — even after a server restart.
    """

    session_row = _get_session_or_404(db, payload.room_name)

    try:
        current_state = session_row.to_state_dict()

        evaluation_output = await asyncio.to_thread(
            evaluation_node,
            current_state,
        )

        current_state.update(evaluation_output)
        current_state["current_question"] = ""
        current_state["next_action"] = "complete_interview"
        current_state["is_complete"] = True

        session_row.update_from_state_dict(current_state)
        db.commit()

        return {
            "status": "success",
            "room_name": payload.room_name,
            "scorecard": current_state["scorecard"],
        }

    except Exception as error:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Interview evaluation failed: {str(error)}",
        )


@app.get("/api/scorecard/{room_name}")
async def get_scorecard(room_name: str, db: Session = Depends(get_db)):
    """
    Look up a session's scorecard by room number/name — works any time
    after /api/evaluate-interview has been called for that room, even
    across server restarts, since this reads from SQLite rather than
    memory.
    """

    session_row = _get_session_or_404(db, room_name)

    if not session_row.is_complete or not session_row.scorecard:
        raise HTTPException(
            status_code=409,
            detail=(
                "This interview hasn't been evaluated yet. "
                "Call /api/evaluate-interview for this room_name first."
            ),
        )

    return {
        "status": "success",
        "room_name": room_name,
        "scorecard": session_row.scorecard,
    }