import os
import re
import sys
import asyncio
from pathlib import Path
from typing import Dict, Any

import httpx
from dotenv import load_dotenv

# Project path setup
ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

LIVEKIT_URL = os.getenv("LIVEKIT_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000").rstrip("/")

from livekit import agents
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli
from livekit.agents.llm import StopResponse
from livekit.plugins import openai, silero

from backend.graph_agents import DEFAULT_GROQ_LLM_MODEL, run_interview_turn
from backend.voice.stt import FasterWhisperSTT, GroqWhisperSTT
from backend.voice.tts import EdgeTTS

GROQ_LLM_MODEL = os.getenv("GROQ_LLM_MODEL", DEFAULT_GROQ_LLM_MODEL)
GROQ_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "en").strip().lower()
STT_PROVIDER = os.getenv(
    "STT_PROVIDER",
    "groq" if GROQ_API_KEY else "local",
).strip().lower()


def _build_stt(whisper_context: str):
    """
    Prefer Groq's hosted whisper-large-v3-turbo wrapped in GroqWhisperSTT,
    which adds local silence/energy gating and verbose_json confidence
    filtering so background noise never triggers hallucinated turns.
    Fall back to local faster-whisper when STT_PROVIDER=local or no key.
    """
    if STT_PROVIDER == "groq" and GROQ_API_KEY:
        print(f"[STT] Using GroqWhisperSTT {GROQ_STT_MODEL} (language={STT_LANGUAGE})")
        return GroqWhisperSTT(
            api_key=GROQ_API_KEY,
            model=GROQ_STT_MODEL,
            language=STT_LANGUAGE,
            prompt=whisper_context,
        )

    model_size = os.getenv("WHISPER_MODEL_SIZE", "base")
    print(f"[STT] Using local faster-whisper ({model_size})")
    return FasterWhisperSTT(
        model_size=model_size,
        language=STT_LANGUAGE if STT_LANGUAGE != "auto" else "en",
        initial_prompt=whisper_context,
    )


async def get_session_state(
    room_name: str,
    client: httpx.AsyncClient,
) -> Dict[str, Any]:
    """Read the current interview session from FastAPI."""
    response = await client.get(
        f"{FASTAPI_URL}/api/get-session-state/{room_name}",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


async def save_session_state(
    room_name: str,
    state: Dict[str, Any],
    client: httpx.AsyncClient,
) -> bool:
    """
    Save transcript, next question, coverage summary, completion state, and
    scorecard to FastAPI. Returns False if the session was already finalized
    remotely (HTTP 409) so the worker stops instead of overwriting it.
    """
    payload = {
        "room_name": room_name,
        "session_transcript": state.get("session_transcript", []),
        "current_question_index": state.get("current_question_index", 0),
        "current_question": state.get("current_question", ""),
        "next_action": state.get("next_action", "ask_question"),
        "coverage_summary": state.get("coverage_summary", ""),
        "is_complete": state.get("is_complete", False),
        "scorecard": state.get("scorecard", {}),
    }

    response = await client.post(
        f"{FASTAPI_URL}/api/update-session",
        json=payload,
        timeout=30,
    )
    if response.status_code == 409:
        return False
    response.raise_for_status()
    return True


class InterviewVoiceAgent(Agent):
    """
    A LiveKit agent that gives every final user answer to LangGraph,
    instead of allowing a general chat response.
    """

    def __init__(
        self,
        room_name: str,
        session_state: Dict[str, Any],
        http_client: httpx.AsyncClient,
    ):
        super().__init__(
            instructions=(
                "You are a professional mock interviewer. "
                "The interview workflow decides the exact next question. "
                "Do not invent unrelated questions."
            )
        )

        self.room_name = room_name
        self.session_state = session_state
        self.http_client = http_client

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        """
        Called after VAD detects that the candidate has stopped speaking
        and STT has produced the final transcript.
        """

        user_answer = new_message.text_content.strip()

        if not user_answer:
            raise StopResponse()

        print(f"Candidate: {user_answer}")

        try:
            # Check latest remote state first so we don't waste an LLM call
            # or overwrite a scorecard if the candidate ended manually.
            latest_remote = await get_session_state(self.room_name, self.http_client)
            if latest_remote.get("is_complete"):
                self.session_state = latest_remote
                print("Session already completed remotely; ignoring extra voice turn.")
                raise StopResponse()

            # The LangGraph model is synchronous, so run it outside
            # LiveKit's async event loop.
            result = await asyncio.to_thread(
                run_interview_turn,
                self.session_state,
                user_answer,
            )

            # Keep all existing session data and update it with the new result.
            self.session_state.update(result)

            # Make the latest transcript/question/scorecard visible to Streamlit.
            saved = await save_session_state(
                self.room_name,
                self.session_state,
                self.http_client,
            )
            if not saved:
                print("Session completed remotely during turn; skipping follow-up.")
                self.session_state["is_complete"] = True
                raise StopResponse()

            # The graph has decided enough evidence exists.
            if self.session_state.get("is_complete"):
                await self.session.say(
                    "Thank you for completing the interview. "
                    "Your performance scorecard is now ready.",
                    allow_interruptions=False,
                )
                raise StopResponse()

            # The graph has supplied the next question or focused follow-up.
            next_question = self.session_state.get("current_question", "")

            if next_question:
                print(f"Interviewer: {next_question}")

                await self.session.say(
                    next_question,
                    allow_interruptions=True,
                )

            raise StopResponse()

        except StopResponse:
            raise

        except Exception as error:
            print(f"Voice interview processing error: {error}")

            await self.session.say(
                "I had trouble processing that answer. "
                "Could you please repeat it?",
                allow_interruptions=True,
            )

            raise StopResponse()


_RESUME_STOPWORDS = {
    "Resume", "Summary", "Objective", "Education", "Experience", "Projects",
    "Project", "Skills", "Technical", "Certifications", "Achievements",
    "Contact", "Email", "Phone", "Address", "LinkedIn", "GitHub", "Languages",
    "Frameworks", "Tools", "University", "College", "Bachelor", "Master",
    "India", "Present", "Current", "Built", "Developed", "Implemented",
    "Created", "Designed", "Using", "Worked", "Responsible",
}


def _extract_resume_vocab(resume_text: str, max_terms: int = 15) -> list[str]:
    """
    Extract likely project/brand/tool proper nouns (e.g. TripMate, Voice AI,
    FastAPI, LangGraph) from the resume for STT vocabulary biasing without
    dumping raw multi-line PDF text into Whisper's prompt.
    """
    if not resume_text:
        return []

    candidates: list[str] = []
    # 1. CamelCase / PascalCase / mixed-case tech & project names (e.g. TripMate, LangGraph, FastAPI)
    for match in re.findall(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}(?:\s+[A-Z]{2,})?)\b", resume_text):
        candidates.append(match.strip())

    # 2. Short capitalized 2-3 word phrases (e.g. "Voice AI", "TripMate AI", "Mock Interview")
    for match in re.findall(r"\b[A-Z][A-Za-z0-9]+(?:\s+(?:AI|ML|API|App|Bot|Pro|Hub|[A-Z][A-Za-z0-9]+)){1,2}\b", resume_text):
        candidates.append(match.strip())

    seen = set()
    terms = []
    for term in candidates:
        parts = term.split()
        if all(p in _RESUME_STOPWORDS for p in parts):
            continue
        if len(term) < 2 or len(term) > 32:
            continue
        key = term.lower()
        if key not in seen:
            seen.add(key)
            terms.append(term)
        if len(terms) >= max_terms:
            break
    return terms


def _build_stt_prompt(session_state: Dict[str, Any]) -> str:
    """Build a concise single-line vocabulary prompt for Whisper STT."""
    terms: list[str] = []
    seen = set()
    for raw in list(session_state.get("key_skills", [])) + _extract_resume_vocab(
        session_state.get("resume_text", "")
    ):
        cleaned = " ".join(str(raw).split()).strip(" ,.;:")
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            terms.append(cleaned)

    if not terms:
        return "Technical mock interview."

    prompt = "Technical mock interview. Terms: " + ", ".join(terms)
    return prompt[:280].rsplit(",", 1)[0] + "." if len(prompt) > 280 else prompt + "."


async def entrypoint(ctx: JobContext):
    await ctx.connect(auto_subscribe=agents.AutoSubscribe.AUDIO_ONLY)

    room_name = ctx.room.name
    print(f"Voice AI connected to interview room: {room_name}")

    http_client = httpx.AsyncClient()

    async def _close_http_client():
        await http_client.aclose()

    ctx.add_shutdown_callback(_close_http_client)

    try:
        session_state = await get_session_state(room_name, http_client)

    except Exception as error:
        print(f"Could not load interview session: {error}")
        raise RuntimeError(
            f"No FastAPI interview session was found for room '{room_name}'."
        )

    first_question = session_state.get(
        "current_question",
        "Please introduce yourself and describe a project you are proud of.",
    )

    # Bias Whisper toward candidate skills + clean project/proper-noun terms
    # extracted from the resume (no raw multi-line PDF dumps).
    whisper_context = _build_stt_prompt(session_state)
    print(f"[STT] Vocabulary prompt: {whisper_context}")

    voice_agent = InterviewVoiceAgent(
        room_name=room_name,
        session_state=session_state,
        http_client=http_client,
    )

    session = AgentSession(
        # Defaults to Groq whisper-large-v3-turbo when GROQ_API_KEY is set;
        # set STT_PROVIDER=local in .env to use local faster-whisper instead.
        stt=_build_stt(whisper_context),
        # Groq's free tier, reached through its OpenAI-compatible endpoint.
        # This LLM is never actually used to generate a reply (the agent
        # always raises StopResponse after calling LangGraph directly) but
        # AgentSession requires one to be configured.
        llm=openai.LLM(
            model=GROQ_LLM_MODEL,
            api_key=GROQ_API_KEY,
            base_url="https://api.groq.com/openai/v1",
        ),
        # Local, free TTS (edge-tts) instead of Google Cloud TTS.
        tts=EdgeTTS(),
        # Use stricter VAD thresholds so ambient noise/breathing doesn't
        # trigger false turns, while still giving candidates natural pauses.
        vad=silero.VAD.load(
            activation_threshold=0.65,
            min_speech_duration=0.3,
            min_silence_duration=1.3,
            prefix_padding_duration=0.5,
        ),
        turn_handling={
            "turn_detection": "vad",
            "endpointing": {
                "min_delay": 0.6,
                "max_delay": 5.0,
            },
        },
    )

    await session.start(
        room=ctx.room,
        agent=voice_agent,
    )

    # Wait for the candidate participant so the opening question isn't spoken
    # into an empty room before their audio finishes connecting.
    try:
        await asyncio.wait_for(ctx.wait_for_participant(), timeout=30)
    except asyncio.TimeoutError:
        print("Timed out waiting for candidate participant; speaking anyway.")

    # Speak the opening question generated from resume/JD analysis.
    await session.say(
        first_question,
        allow_interruptions=True,
    )


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            ws_url=LIVEKIT_URL,
            api_key=LIVEKIT_API_KEY,
            api_secret=LIVEKIT_API_SECRET,
            # Render sets $PORT; default to 8081 for local/prod health server.
            port=int(os.getenv("PORT", "8081")),
            # Named so LiveKit Cloud's Console tester can find and select
            # this worker. Without a name, it only joins rooms via
            # automatic dispatch and won't show up as a selectable agent.
            agent_name="mock-interviewer",
        )
    )