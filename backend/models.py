from datetime import datetime, timezone

from sqlalchemy import Column, String, Integer, Float, Text, DateTime, Boolean, JSON

from backend.database import Base


class InterviewSession(Base):
    """
    One row per interview session, keyed by room_name (the same identifier
    already used throughout main.py and voice_pipeline.py).

    Complex nested data (transcript, roadmap, scorecard) is stored as JSON
    columns rather than split into separate tables — simplest option that
    still gives us real persistence across server restarts, which is the
    actual problem we're solving (the old in-memory ACTIVE_SESSIONS dict
    losing everything on every uvicorn restart).
    """

    __tablename__ = "sessions"

    room_name = Column(String, primary_key=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    resume_text = Column(Text, nullable=True)
    jd_text = Column(Text, nullable=True)
    experience_level = Column(String, nullable=True)
    round_type = Column(String, nullable=True)
    difficulty = Column(String, nullable=True)
    interview_duration_minutes = Column(Integer, nullable=True)
    interview_started_at = Column(Float, nullable=True)

    key_skills = Column(JSON, default=list)
    identified_gaps = Column(JSON, default=list)
    question_roadmap = Column(JSON, default=list)

    current_question_index = Column(Integer, default=0)
    current_question = Column(Text, default="")
    next_action = Column(String, default="")
    coverage_summary = Column(Text, default="")
    is_complete = Column(Boolean, default=False)

    session_transcript = Column(JSON, default=list)
    scorecard = Column(JSON, default=dict)

    def to_state_dict(self) -> dict:
        """Reconstruct the InterviewState-shaped dict that graph_agents.py expects."""
        return {
            "resume_text": self.resume_text or "",
            "jd_text": self.jd_text or "",
            "experience_level": self.experience_level or "",
            "round_type": self.round_type or "",
            "difficulty": self.difficulty or "",
            "interview_duration_minutes": self.interview_duration_minutes or 10,
            "interview_started_at": self.interview_started_at or 0.0,
            "key_skills": self.key_skills or [],
            "identified_gaps": self.identified_gaps or [],
            "question_roadmap": self.question_roadmap or [],
            "current_question_index": self.current_question_index or 0,
            "current_question": self.current_question or "",
            "next_action": self.next_action or "",
            "coverage_summary": self.coverage_summary or "",
            "is_complete": bool(self.is_complete),
            "session_transcript": self.session_transcript or [],
            "scorecard": self.scorecard or {},
        }

    def update_from_state_dict(self, state: dict) -> None:
        """Write an InterviewState-shaped dict's fields back onto this row."""
        self.resume_text = state.get("resume_text", self.resume_text)
        self.jd_text = state.get("jd_text", self.jd_text)
        self.experience_level = state.get("experience_level", self.experience_level)
        self.round_type = state.get("round_type", self.round_type)
        self.difficulty = state.get("difficulty", self.difficulty)
        self.interview_duration_minutes = state.get(
            "interview_duration_minutes", self.interview_duration_minutes
        )
        self.interview_started_at = state.get(
            "interview_started_at", self.interview_started_at
        )
        self.key_skills = state.get("key_skills", self.key_skills)
        self.identified_gaps = state.get("identified_gaps", self.identified_gaps)
        self.question_roadmap = state.get("question_roadmap", self.question_roadmap)
        self.current_question_index = state.get(
            "current_question_index", self.current_question_index
        )
        self.current_question = state.get("current_question", self.current_question)
        self.next_action = state.get("next_action", self.next_action)
        self.coverage_summary = state.get("coverage_summary", self.coverage_summary)
        self.is_complete = state.get("is_complete", self.is_complete)
        self.session_transcript = state.get(
            "session_transcript", self.session_transcript
        )
        self.scorecard = state.get("scorecard", self.scorecard)