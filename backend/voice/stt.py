"""
Local, free-forever STT plugin for LiveKit Agents, backed by faster-whisper.

Replaces livekit.plugins.google.STT() (which bills against a Google Cloud
account) with a fully local model — no API key, no per-minute cost.

NOTE ON VERSION SENSITIVITY:
LiveKit's internal `livekit.agents.stt.STT` base class has changed method
names/signatures across versions in the past. This is written against the
stable, documented "non-streaming recognize" pattern. If you hit an error
like "abstract method not implemented" or a signature mismatch on import,
run:
    pip show livekit-agents
and check https://docs.livekit.io/agents/build/stt/ for your installed
version's exact base class — the fix is almost always a one-line rename,
not a rewrite. Paste me the error and I'll patch it immediately.
"""

import asyncio
import numpy as np
from faster_whisper import WhisperModel

from livekit import rtc
from livekit.agents import stt, utils


WHISPER_SAMPLE_RATE = 16000


def _resample_linear(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """
    Simple linear-interpolation resampler (no external audio libs needed).
    Not audiophile-grade, but more than sufficient for speech recognition,
    and crucially fixes the actual bug: feeding Whisper audio at the wrong
    sample rate distorts pitch/speed and causes fluent-sounding but wrong
    hallucinated transcriptions.
    """
    if orig_sr == target_sr or len(samples) == 0:
        return samples

    duration = len(samples) / orig_sr
    target_len = max(1, int(duration * target_sr))
    orig_indices = np.linspace(0, len(samples) - 1, num=len(samples))
    target_indices = np.linspace(0, len(samples) - 1, num=target_len)
    return np.interp(target_indices, orig_indices, samples).astype(np.float32)


class FasterWhisperSTT(stt.STT):
    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "en",
        initial_prompt: str = "",
    ):
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=False, interim_results=False)
        )
        self._language = language
        # Biases Whisper's decoding toward specific vocabulary — critical
        # for proper nouns / made-up project names (e.g. "TripMate") that
        # a general-purpose Whisper model has never seen and will
        # otherwise mishear as the closest-sounding real words/phrases.
        self._initial_prompt = initial_prompt
        # Loaded once per process; reused across every recognize() call.
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: str | None = None,
        conn_options=None,
    ) -> stt.SpeechEvent:
        combined = rtc.combine_audio_frames(buffer)

        # int16 PCM -> float32 in [-1, 1], the format faster-whisper expects.
        audio_np = (
            np.frombuffer(combined.data, dtype=np.int16).astype(np.float32) / 32768.0
        )

        incoming_sample_rate = getattr(combined, "sample_rate", WHISPER_SAMPLE_RATE)
        num_channels = getattr(combined, "num_channels", 1)

        # DIAGNOSTIC: log the real incoming audio format once, so we can
        # confirm actual values instead of assuming them. Safe to remove
        # once confirmed correct.
        print(
            f"[FasterWhisperSTT] incoming audio: sample_rate={incoming_sample_rate}, "
            f"num_channels={num_channels}, raw_samples={len(audio_np)}"
        )

        # If audio is stereo/multi-channel, the raw bytes are interleaved
        # per-channel samples (e.g. L,R,L,R,...). Treating that directly as
        # mono corrupts the waveform just as badly as a sample-rate
        # mismatch does — every other "sample" is actually a different
        # channel, not the next moment in time.
        if num_channels > 1:
            audio_np = audio_np.reshape(-1, num_channels).mean(axis=1)

        # CRITICAL: LiveKit audio typically arrives at 48kHz, but Whisper
        # expects 16kHz. Without this, audio is fed in at the wrong speed,
        # producing fluent-sounding but wrong ("hallucinated") transcripts.
        if incoming_sample_rate != WHISPER_SAMPLE_RATE:
            audio_np = _resample_linear(
                audio_np, incoming_sample_rate, WHISPER_SAMPLE_RATE
            )

        lang = language or self._language

        def _transcribe():
            segments, _ = self._model.transcribe(
                audio_np,
                language=lang,
                initial_prompt=self._initial_prompt or None,
                # Ask faster-whisper for its own confidence signals so we
                # can detect and drop hallucinated text on unclear audio,
                # instead of silently feeding garbage into the LLM.
                condition_on_previous_text=False,
            )

            kept_text = []
            for seg in segments:
                # no_speech_prob: how likely this segment is actually
                # silence/noise rather than real speech.
                # avg_logprob: the model's own confidence in its words —
                # very negative values mean it's guessing, not hearing.
                is_low_confidence = (
                    seg.no_speech_prob > 0.6 or seg.avg_logprob < -1.0
                )
                if not is_low_confidence:
                    kept_text.append(seg.text.strip())

            return " ".join(kept_text).strip()

        # faster-whisper is synchronous/CPU-bound — never call it directly
        # inside the async event loop or it will block all other agents.
        text = await asyncio.to_thread(_transcribe)

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(text=text, language=lang)],
        )