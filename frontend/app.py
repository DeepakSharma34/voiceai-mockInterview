import os
import sys
import uuid
import json
from pathlib import Path
from typing import Dict, Any

import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv


# Project path setup
ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

FASTAPI_URL = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000").rstrip("/")
LIVEKIT_URL = os.getenv("LIVEKIT_URL", "")

st.set_page_config(
    page_title="Voice AI Mock Interviewer",
    page_icon="🎙️",
    layout="wide",
)


def parse_resume_pdf(uploaded_file) -> str | None:
    """Upload the resume PDF to FastAPI /api/parse-resume for safe parsing & cleanup."""

    try:
        response = requests.post(
            f"{FASTAPI_URL}/api/parse-resume",
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    "application/pdf",
                )
            },
            timeout=30,
        )

        if response.status_code == 200:
            return response.json().get("resume_text", "")

        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text

        st.error(f"Could not parse resume PDF: {detail}")

    except requests.RequestException:
        st.error(
            f"Could not connect to FastAPI at {FASTAPI_URL}. "
            "Make sure the FastAPI backend is running."
        )

    return None


def start_interview(payload: Dict[str, Any]) -> Dict[str, Any] | None:
    """Create an interview session through FastAPI."""

    try:
        response = requests.post(
            f"{FASTAPI_URL}/api/start-interview",
            json=payload,
            timeout=90,
        )

        if response.status_code == 200:
            return response.json()

        st.error(f"Could not start the interview: {response.text}")

    except requests.RequestException:
        st.error(
            f"Could not connect to FastAPI at {FASTAPI_URL}. "
            "Make sure the FastAPI backend is running."
        )

    return None


def get_livekit_token(room_name: str, participant_identity: str) -> str | None:
    """Request a participant token for the unique interview room."""

    try:
        response = requests.post(
            f"{FASTAPI_URL}/api/get-livekit-token",
            json={
                "room_name": room_name,
                "participant_identity": participant_identity,
            },
            timeout=15,
        )

        if response.status_code == 200:
            return response.json().get("token")

        st.error(f"Could not create the voice token: {response.text}")

    except requests.RequestException:
        st.error("Could not connect to FastAPI to create a LiveKit token.")

    return None


def get_session_state(room_name: str) -> Dict[str, Any] | None:
    """Read the current transcript, question, and scorecard."""

    try:
        response = requests.get(
            f"{FASTAPI_URL}/api/get-session-state/{room_name}",
            timeout=10,
        )

        if response.status_code == 200:
            return response.json()

    except requests.RequestException:
        pass

    return None


def end_interview(room_name: str) -> Dict[str, Any] | None:
    """Manually finish an interview and request the scorecard."""

    try:
        response = requests.post(
            f"{FASTAPI_URL}/api/evaluate-interview",
            json={"room_name": room_name},
            timeout=90,
        )

        if response.status_code == 200:
            return response.json()

        st.error(f"Could not generate the scorecard: {response.text}")

    except requests.RequestException:
        st.error("Could not connect to FastAPI for evaluation.")

    return None


def render_livekit_voice_client(livekit_url: str, token: str) -> None:
    """
    Creates a small browser client for LiveKit:
    - browser asks for microphone permission
    - candidate microphone is published to the room
    - AI audio is played through the browser speaker
    """

    safe_url = json.dumps(livekit_url)
    safe_token = json.dumps(token)

    livekit_html = f"""
    <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>

    <style>
        html, body {{
            margin: 0;
            padding: 0;
            background: transparent;
            color: #f9fafb;
            font-family: Arial, sans-serif;
            overflow: hidden;
        }}

        .voice-card {{
            box-sizing: border-box;
            padding: 24px 20px 22px;
            border-radius: 14px;
            background: linear-gradient(135deg, #111827, #1f2937);
            text-align: center;
        }}

        .voice-card h3 {{
            margin: 6px 0 8px;
            font-size: 20px;
        }}

        .status {{
            display: inline-block;
            margin: 8px 0 14px;
            padding: 8px 14px;
            border-radius: 999px;
            background: #374151;
            font-size: 14px;
        }}

        .orb {{
            width: 82px;
            height: 82px;
            margin: 6px auto 14px;
            border-radius: 50%;
            background: #4f46e5;
            box-shadow: 0 0 0 12px rgba(79, 70, 229, 0.18);
        }}

        .orb.connected {{
            background: #10b981;
            box-shadow: 0 0 0 12px rgba(16, 185, 129, 0.2);
        }}

        .orb.speaking {{
            animation: pulse 1.2s infinite;
            background: #10b981;
            box-shadow: 0 0 0 16px rgba(16, 185, 129, 0.32);
        }}

        @keyframes pulse {{
            0% {{ transform: scale(1); }}
            50% {{ transform: scale(1.12); }}
            100% {{ transform: scale(1); }}
        }}

        button {{
            border: 0;
            border-radius: 8px;
            padding: 10px 16px;
            margin: 5px;
            cursor: pointer;
            font-size: 14px;
            color: white;
            background: #4f46e5;
        }}

        button.secondary {{
            background: #374151;
        }}

        button:disabled {{
            opacity: 0.5;
            cursor: not-allowed;
        }}
    </style>

    <div class="voice-card">
        <div id="voice-orb" class="orb"></div>
        <h3>Live Voice Interview</h3>
        <div id="voice-status" class="status">Not connected</div>
        <br>
        <button id="connect-button">Connect Microphone</button>
        <button id="mute-button" class="secondary" disabled>Mute Microphone</button>
    </div>

    <script>
        const livekitUrl = {safe_url};
        const token = {safe_token};

        let room = null;
        let microphoneEnabled = false;

        const statusElement = document.getElementById("voice-status");
        const connectButton = document.getElementById("connect-button");
        const muteButton = document.getElementById("mute-button");
        const voiceOrb = document.getElementById("voice-orb");

        function setStatus(message) {{
            statusElement.textContent = message;
        }}

        function attachRemoteAudio(track) {{
            const element = track.attach();
            element.autoplay = true;
            document.body.appendChild(element);
        }}

        connectButton.addEventListener("click", async () => {{
            try {{
                if (room) {{
                    try {{
                        await room.disconnect();
                    }} catch (_) {{}}
                    room = null;
                }}

                setStatus("Connecting to interview room...");

                room = new LivekitClient.Room();

                room.on(
                    LivekitClient.RoomEvent.TrackSubscribed,
                    (track) => {{
                        if (track.kind === LivekitClient.Track.Kind.Audio) {{
                            attachRemoteAudio(track);
                        }}
                    }}
                );

                room.on(
                    LivekitClient.RoomEvent.ActiveSpeakersChanged,
                    (speakers) => {{
                        voiceOrb.classList.toggle("speaking", speakers.length > 0);
                    }}
                );

                room.on(
                    LivekitClient.RoomEvent.Disconnected,
                    () => {{
                        microphoneEnabled = false;
                        setStatus("Disconnected");
                        voiceOrb.classList.remove("connected", "speaking");
                        connectButton.disabled = false;
                        muteButton.disabled = true;
                        muteButton.textContent = "Mute Microphone";
                    }}
                );

                await room.connect(livekitUrl, token);
                await room.startAudio();
                await room.localParticipant.setMicrophoneEnabled(true);

                microphoneEnabled = true;

                setStatus("Connected — microphone is on");
                voiceOrb.classList.add("connected");

                connectButton.disabled = true;
                muteButton.disabled = false;
                muteButton.textContent = "Mute Microphone";

            }} catch (error) {{
                console.error(error);
                setStatus("Connection failed — check microphone permission");
            }}
        }});

        muteButton.addEventListener("click", async () => {{
            if (!room) return;

            microphoneEnabled = !microphoneEnabled;

            await room.localParticipant.setMicrophoneEnabled(microphoneEnabled);

            muteButton.textContent = microphoneEnabled
                ? "Mute Microphone"
                : "Unmute Microphone";

            setStatus(
                microphoneEnabled
                    ? "Connected — microphone is on"
                    : "Connected — microphone is muted"
            );
        }});
    </script>
    """

    components.html(livekit_html, height=320)


# Session-state defaults
defaults = {
    "stage": "setup",
    "room_name": "",
    "participant_identity": "",
    "livekit_token": "",
    "interview_state": {},
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------
# PAGE 1: INTERVIEW SETUP
# ---------------------------------------------------
if st.session_state.stage == "setup":
    st.title("🎙️ Voice AI Mock Interviewer")

    st.write(
        "Upload a resume, paste the job description, and configure "
        "your personalized voice mock interview."
    )

    left_column, right_column = st.columns(2)

    with left_column:
        uploaded_resume = st.file_uploader(
            "Upload Resume (PDF)",
            type=["pdf"],
        )

        experience_level = st.selectbox(
            "Experience Level",
            options=["Fresher", "Intern", "Experienced"],
        )

        interview_duration = st.selectbox(
            "Interview Duration",
            options=[10, 20, 30],
            format_func=lambda minutes: f"{minutes} minutes",
        )

    with right_column:
        jd_input = st.text_area(
            "Target Job Description",
            height=220,
            placeholder="Paste the complete job description here...",
        )

        round_type = st.selectbox(
            "Interview Round",
            options=["Technical", "HR"],
        )

        difficulty = st.selectbox(
            "Difficulty",
            options=["Easy", "Medium", "Hard", "Stress-Test"],
            index=1,
        )

    if st.button("Analyze Profile & Start Interview", type="primary"):
        if not uploaded_resume:
            st.warning("Please upload your resume PDF first.")

        elif not jd_input.strip():
            st.warning("Please paste the job description first.")

        elif not LIVEKIT_URL:
            st.error("LIVEKIT_URL is missing from your .env file.")

        else:
            with st.spinner("Analyzing your resume and preparing the interview..."):
                resume_text = parse_resume_pdf(uploaded_resume)

                result = (
                    start_interview(
                        {
                            "resume_text": resume_text,
                            "jd_text": jd_input,
                            "experience_level": experience_level,
                            "round_type": round_type,
                            "difficulty": difficulty,
                            "interview_duration_minutes": interview_duration,
                        }
                    )
                    if resume_text
                    else None
                )

            if result:
                room_name = result["room_name"]
                participant_identity = f"candidate-{uuid.uuid4().hex[:8]}"

                token = get_livekit_token(
                    room_name=room_name,
                    participant_identity=participant_identity,
                )

                if token:
                    st.session_state.room_name = room_name
                    st.session_state.participant_identity = participant_identity
                    st.session_state.livekit_token = token
                    st.session_state.interview_state = result["state"]
                    st.session_state.stage = "active_interview"
                    st.rerun()


# ---------------------------------------------------
# PAGE 2: LIVE INTERVIEW STUDIO
# ---------------------------------------------------
elif st.session_state.stage == "active_interview":
    st.title("🎙️ Interview Studio")

    room_name = st.session_state.room_name
    state = st.session_state.interview_state

    top_left, top_right = st.columns([2, 1])

    with top_left:
        if st.session_state.livekit_token:
            render_livekit_voice_client(
                LIVEKIT_URL,
                st.session_state.livekit_token,
            )
        else:
            st.error("No LiveKit token found. Return to setup and start again.")

    with top_right:
        st.subheader("Interview Details")
        st.write(f"**Round:** {state.get('round_type', 'Technical')}")
        st.write(f"**Difficulty:** {state.get('difficulty', 'Medium')}")
        st.write(
            f"**Duration:** {state.get('interview_duration_minutes', 10)} minutes"
        )

        st.subheader("Skills Detected")
        st.write(", ".join(state.get("key_skills", [])) or "Analyzing...")

        st.subheader("Focus Areas")
        st.write(", ".join(state.get("identified_gaps", [])) or "No major gaps found.")

    st.divider()
    st.subheader("Live Transcript")

    # Streamlit refreshes only this transcript area every two seconds.
    @st.fragment(run_every="2s")
    def live_transcript():
        latest_state = get_session_state(room_name)

        if latest_state:
            st.session_state.interview_state = latest_state

            transcript = latest_state.get("session_transcript", [])

            if not transcript:
                st.info("Waiting for the interview to begin...")
            else:
                for message in transcript:
                    role = message.get("role", "candidate")
                    text = message.get("text", "")

                    if role == "interviewer":
                        st.chat_message("assistant").write(text)
                    else:
                        st.chat_message("user").write(text)

            if latest_state.get("is_complete"):
                st.success("Interview complete. Your scorecard is ready.")
                if st.button("View Scorecard Now", type="primary", key="fragment_open_scorecard"):
                    st.session_state.stage = "scorecard"
                    st.rerun(scope="app")

    live_transcript()

    st.divider()

    left_button, right_button = st.columns(2)

    with left_button:
        if st.button("End Interview & Generate Scorecard", type="primary"):
            with st.spinner("Generating your scorecard..."):
                result = end_interview(room_name)

            if result:
                latest_state = get_session_state(room_name)

                if latest_state:
                    st.session_state.interview_state = latest_state

                st.session_state.stage = "scorecard"
                st.rerun()

    with right_button:
        if st.button("Open Scorecard"):
            latest_state = get_session_state(room_name)

            if latest_state and latest_state.get("is_complete"):
                st.session_state.interview_state = latest_state
                st.session_state.stage = "scorecard"
                st.rerun()
            else:
                st.info("The interview is still running.")


# ---------------------------------------------------
# PAGE 3: ANALYTICS / SCORECARD
# ---------------------------------------------------
elif st.session_state.stage == "scorecard":
    st.title("📊 Interview Performance Scorecard")

    room_name = st.session_state.room_name
    latest_state = get_session_state(room_name)

    if latest_state:
        st.session_state.interview_state = latest_state

    state = st.session_state.interview_state
    scorecard = state.get("scorecard", {})

    if not scorecard:
        st.warning("No scorecard has been generated yet.")

    else:
        overall_score = scorecard.get("overall_score", "N/A")

        st.metric("Overall Score", f"{overall_score} / 100")

        st.divider()

        technical_column, communication_column = st.columns(2)

        with technical_column:
            st.subheader("Technical Evaluation")
            st.write(
                scorecard.get(
                    "technical_feedback",
                    "No technical feedback generated.",
                )
            )

        with communication_column:
            st.subheader("Communication Evaluation")
            st.write(
                scorecard.get(
                    "communication_feedback",
                    "No communication feedback generated.",
                )
            )

        st.divider()

        strengths_column, weaknesses_column = st.columns(2)

        with strengths_column:
            st.success("### Strengths")

            for item in scorecard.get("strengths", []):
                st.write(f"- {item}")

        with weaknesses_column:
            st.warning("### Areas for Growth")

            for item in scorecard.get("weaknesses", []):
                st.write(f"- {item}")

        st.divider()
        st.subheader("Actionable Improvement Tips")

        for tip in scorecard.get("actionable_tips", []):
            st.write(f"- {tip}")

        st.divider()
        st.subheader("Full Interview Transcript")

        for message in state.get("session_transcript", []):
            role = message.get("role", "candidate")
            text = message.get("text", "")

            if role == "interviewer":
                st.chat_message("assistant").write(text)
            else:
                st.chat_message("user").write(text)

    if st.button("Start New Interview", type="primary"):
        for key, value in defaults.items():
            st.session_state[key] = value

        st.rerun()