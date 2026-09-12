import os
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
GROQ_LLM_MODEL = os.getenv("GROQ_LLM_MODEL", "llama-3.1-8b-instant")

FASTAPI_URL = "http://127.0.0.1:8000"

from livekit import agents
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli
from livekit.agents.llm import StopResponse
from livekit.plugins import openai, silero

from backend.graph_agents import run_interview_turn
from backend.voice.stt import FasterWhisperSTT
from backend.voice.tts import EdgeTTS


async def get_session_state(room_name: str) -> Dict[str, Any]:
    """Read the current interview session from FastAPI."""

    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"{FASTAPI_URL}/api/get-session-state/{room_name}",
            timeout=10,
        )
        response.raise_for_status()
        return response.json()


async def save_session_state(room_name: str, state: Dict[str, Any]) -> None:
    """Save transcript, next question, completion state, and scorecard to FastAPI."""

    payload = {
        "room_name": room_name,
        "session_transcript": state.get("session_transcript", []),
        "current_question_index": state.get("current_question_index", 0),
        "current_question": state.get("current_question", ""),
        "next_action": state.get("next_action", "ask_question"),
        "is_complete": state.get("is_complete", False),
        "scorecard": state.get("scorecard", {}),
    }

    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{FASTAPI_URL}/api/update-session",
            json=payload,
            timeout=30,
        )
        response.raise_for_status()


class InterviewVoiceAgent(Agent):
    """
    A LiveKit agent that gives every final user answer to LangGraph,
    instead of allowing a general chat response.
    """

    def __init__(self, room_name: str, session_state: Dict[str, Any]):
        super().__init__(
            instructions=(
                "You are a professional mock interviewer. "
                "The interview workflow decides the exact next question. "
                "Do not invent unrelated questions."
            )
        )

        self.room_name = room_name
        self.session_state = session_state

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
            await save_session_state(self.room_name, self.session_state)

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


async def entrypoint(ctx: JobContext):
    await ctx.connect(auto_subscribe=agents.AutoSubscribe.AUDIO_ONLY)

    room_name = ctx.room.name
    print(f"Voice AI connected to interview room: {room_name}")

    try:
        session_state = await get_session_state(room_name)

    except Exception as error:
        print(f"Could not load interview session: {error}")
        raise RuntimeError(
            f"No FastAPI interview session was found for room '{room_name}'."
        )

    first_question = session_state.get(
        "current_question",
        "Please introduce yourself and describe a project you are proud of.",
    )

    # Bias Whisper toward this candidate's actual vocabulary — project
    # names, skills, tools — so proper nouns like "TripMate" get
    # recognized correctly instead of mis-heard as the closest-sounding
    # real words. Keep this short; very long prompts get truncated/ignored.
    key_skills = ", ".join(session_state.get("key_skills", []))
    resume_snippet = session_state.get("resume_text", "")[:400]
    whisper_context = (
        f"Interview context. Candidate skills: {key_skills}. "
        f"Resume excerpt: {resume_snippet}"
    ).strip()

    voice_agent = InterviewVoiceAgent(
        room_name=room_name,
        session_state=session_state,
    )

    session = AgentSession(
        # Local, free-forever STT (faster-whisper) instead of Google Cloud STT.
        stt=FasterWhisperSTT(
            model_size=os.getenv("WHISPER_MODEL_SIZE", "base"),
            initial_prompt=whisper_context,
        ),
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
        vad=silero.VAD.load(),
    )

    await session.start(
        room=ctx.room,
        agent=voice_agent,
    )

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
            # Named so LiveKit Cloud's Console tester can find and select
            # this worker. Without a name, it only joins rooms via
            # automatic dispatch and won't show up as a selectable agent.
            agent_name="mock-interviewer",
        )
    )