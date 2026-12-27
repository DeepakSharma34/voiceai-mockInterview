"""
Local-cost-free TTS plugin for LiveKit Agents, backed by edge-tts
(Microsoft Edge's neural voices — free, no API key).

Replaces livekit.plugins.google.TTS() (bills against Google Cloud).

REQUIRES ffmpeg on the host machine (edge-tts returns mp3, which we decode
to PCM for LiveKit). Install with:
    sudo apt-get install ffmpeg      # Debian/Ubuntu
    brew install ffmpeg              # macOS

NOTE ON VERSION SENSITIVITY: same caveat as stt.py — LiveKit's TTS plugin
base class (ChunkedStream / AudioEmitter) has had a couple of shapes across
releases. This targets the current documented AudioEmitter pattern. If the
import or a method signature errors, send me the traceback — likely a small
rename, not a redesign.
"""

import asyncio
import io
import re
import uuid
import edge_tts
from pydub import AudioSegment

from livekit.agents import tts


DEFAULT_VOICE = "en-US-GuyNeural"   # try "en-US-JennyNeural" for a female voice
SAMPLE_RATE = 24000
NUM_CHANNELS = 1
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_into_chunks(text: str) -> list[str]:
    """Split multi-sentence text so the first sentence can play sooner."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    return parts if parts else [cleaned]


class EdgeTTS(tts.TTS):
    def __init__(self, voice: str = DEFAULT_VOICE):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
        )
        self._voice = voice

    def synthesize(self, text: str, *, conn_options) -> "EdgeTTSChunkedStream":
        return EdgeTTSChunkedStream(
            tts=self, input_text=text, voice=self._voice, conn_options=conn_options
        )


class EdgeTTSChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: "EdgeTTS", input_text: str, voice: str, conn_options):
        # The framework always supplies a real conn_options when it calls
        # synthesize() internally — that's why the base class requires it.
        # We just forward it through, rather than guessing a default.
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._voice = voice

    async def _synthesize_chunk_pcm(self, text: str) -> bytes:
        communicate = edge_tts.Communicate(text, self._voice)

        mp3_bytes = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_bytes.extend(chunk["data"])

        if not mp3_bytes:
            return b""

        # Decode mp3 -> mono 16-bit PCM at SAMPLE_RATE (requires ffmpeg).
        # pydub calls ffmpeg synchronously/blocking, so run it off-thread —
        # otherwise it stalls LiveKit's async event loop.
        def _decode():
            audio_segment = (
                AudioSegment.from_file(io.BytesIO(bytes(mp3_bytes)), format="mp3")
                .set_frame_rate(SAMPLE_RATE)
                .set_channels(NUM_CHANNELS)
                .set_sample_width(2)  # 16-bit
            )
            return audio_segment.raw_data

        return await asyncio.to_thread(_decode)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        chunks = _split_into_chunks(self._input_text)

        output_emitter.initialize(
            request_id=str(uuid.uuid4()),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
        )

        # Synthesize and emit sentence-by-sentence so the listener hears the
        # interviewer start speaking without waiting for the entire turn's MP3.
        for sentence in chunks:
            pcm_bytes = await self._synthesize_chunk_pcm(sentence)
            if pcm_bytes:
                output_emitter.push(pcm_bytes)

        output_emitter.flush()