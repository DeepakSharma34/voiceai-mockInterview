# Voice AI Mock Interviewer

A real-time voice mock interview app built with **FastAPI**, **LangGraph + Groq**, **LiveKit Agents**, **faster-whisper**, **edge-tts**, and **Streamlit**.

## Architecture

- **API (`main.py`)**: Parses resume PDFs, generates LiveKit room tokens, runs LangGraph analysis/roadmap/evaluation, and persists sessions in SQLite (`data/interview.db`).
- **Voice Worker (`backend/voice_pipeline.py`)**: Joins LiveKit rooms as `mock-interviewer`, transcribes candidate speech locally with `faster-whisper`, decides the next question via `run_interview_turn`, and speaks back via `edge-tts`.
- **Frontend (`frontend/app.py`)**: Streamlit UI for setup, LiveKit browser microphone widget, live transcript polling, and final scorecard.

## Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=your_livekit_api_key
LIVEKIT_API_SECRET=your_livekit_api_secret

# Optional overrides
GROQ_LLM_MODEL=openai/gpt-oss-120b
STT_PROVIDER=groq
GROQ_STT_MODEL=whisper-large-v3-turbo
STT_LANGUAGE=en
WHISPER_MODEL_SIZE=base
FASTAPI_URL=http://127.0.0.1:8000
CORS_ALLOW_ORIGINS=http://localhost:8501
MAX_RESUME_BYTES=5242880
```

## Run Locally

Install dependencies (requires `ffmpeg` on `PATH` for `edge-tts` MP3 decoding):

```bash
pip install -r requirements.txt
```

Start the three services in separate terminals:

```bash
uvicorn main:app --reload --port 8000
python backend/voice_pipeline.py dev
streamlit run frontend/app.py
```

## Run With Docker Compose

```bash
docker compose up --build
```

- Streamlit UI: `http://localhost:8501`
- FastAPI docs: `http://localhost:8000/docs`

## Run Tests

```bash
pip install pytest
pytest tests/agent_test.py -v
```
