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

from __future__ import annotations

import asyncio
import io
import threading
import wave
from typing import Any
import httpx
import numpy as np

from livekit import rtc
from livekit.agents import stt, utils


WHISPER_SAMPLE_RATE = 16000
_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
_MODEL_CACHE_LOCK = threading.Lock()


def _pcm_int16_to_wav_bytes(pcm_int16: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono int16 PCM samples into an in-memory WAV byte buffer."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_int16.tobytes())
    return buf.getvalue()


class GroqWhisperSTT(stt.STT):
    """
    Groq-hosted Whisper STT with local energy gating and verbose_json
    confidence filtering.

    Plain `openai.STT` against Groq has no silence/no_speech_prob filter,
    so tiny noise bursts (fan, clicks, breathing) get hallucinated into
    random short words like "TEMPY." or "Thank you."
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "whisper-large-v3-turbo",
        language: str = "en",
        prompt: str = "",
        min_duration_sec: float = 0.4,
        min_rms: float = 0.006,
        min_peak: float = 0.03,
    ):
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=False, interim_results=False)
        )
        self._api_key = api_key
        self._model = model
        self._language = language
        self._prompt = " ".join(prompt.split())[:280]
        self._min_duration_sec = min_duration_sec
        self._min_rms = min_rms
        self._min_peak = min_peak
        self._client = httpx.AsyncClient(timeout=20.0)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: str | None = None,
        conn_options=None,
    ) -> stt.SpeechEvent:
        combined = rtc.combine_audio_frames(buffer)
        raw_int16 = np.frombuffer(combined.data, dtype=np.int16)
        incoming_sr = getattr(combined, "sample_rate", WHISPER_SAMPLE_RATE)
        num_channels = getattr(combined, "num_channels", 1)

        if num_channels > 1 and len(raw_int16) > 0:
            raw_int16 = raw_int16.reshape(-1, num_channels).mean(axis=1).astype(np.int16)

        audio_f32 = raw_int16.astype(np.float32) / 32768.0
        duration = len(audio_f32) / incoming_sr if incoming_sr > 0 else 0.0
        rms = float(np.sqrt(np.mean(audio_f32 ** 2))) if len(audio_f32) > 0 else 0.0
        peak = float(np.max(np.abs(audio_f32))) if len(audio_f32) > 0 else 0.0

        lang = language or self._language

        def _empty() -> stt.SpeechEvent:
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[
                    stt.SpeechData(text="", language=lang if lang != "auto" else "en")
                ],
            )

        if duration < self._min_duration_sec or rms < self._min_rms or peak < self._min_peak:
            print(
                f"[GroqWhisperSTT] SKIP noise/silence "
                f"(dur={duration:.2f}s, rms={rms:.4f}, peak={peak:.4f})"
            )
            return _empty()

        wav_bytes = _pcm_int16_to_wav_bytes(raw_int16, incoming_sr)

        form_data: dict[str, str] = {
            "model": self._model,
            "response_format": "verbose_json",
            "temperature": "0",
        }
        if lang and lang != "auto":
            form_data["language"] = lang
        if self._prompt:
            form_data["prompt"] = self._prompt

        response = await self._client.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            data=form_data,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
        )
        response.raise_for_status()
        payload = response.json()

        segments = payload.get("segments") or []
        kept_text: list[str] = []

        if segments:
            for seg in segments:
                seg_text = str(seg.get("text", "")).strip()
                no_speech = float(seg.get("no_speech_prob", 0.0))
                avg_logprob = float(seg.get("avg_logprob", 0.0))
                compression = float(seg.get("compression_ratio", 1.0))

                is_bad = (
                    not seg_text
                    or no_speech > 0.6
                    or avg_logprob < -1.0
                    or compression > 2.4
                )
                status = "DROP" if is_bad else "KEEP"
                print(
                    f"[GroqWhisperSTT] {status} text={seg_text!r} "
                    f"(dur={duration:.2f}s, rms={rms:.4f}, "
                    f"no_speech={no_speech:.2f}, logprob={avg_logprob:.2f}, comp={compression:.2f})"
                )
                if not is_bad:
                    kept_text.append(seg_text)
        else:
            raw_text = str(payload.get("text", "")).strip()
            print(
                f"[GroqWhisperSTT] KEEP(raw) text={raw_text!r} "
                f"(dur={duration:.2f}s, rms={rms:.4f})"
            )
            if raw_text:
                kept_text.append(raw_text)

        final_text = " ".join(kept_text).strip()
        detected_lang = payload.get("language") or (lang if lang != "auto" else "en")

        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(text=final_text, language=str(detected_lang))],
        )


def _get_cached_model(model_size: str, device: str, compute_type: str) -> Any:
    """Reuse loaded WhisperModel instances across sessions in the same worker process."""
    cache_key = (model_size, device, compute_type)
    with _MODEL_CACHE_LOCK:
        model = _MODEL_CACHE.get(cache_key)
        if model is None:
            # Imported lazily so deployments using GroqWhisperSTT don't need
            # faster-whisper installed (keeps Docker images & RAM small).
            from faster_whisper import WhisperModel

            model = WhisperModel(model_size, device=device, compute_type=compute_type)
            _MODEL_CACHE[cache_key] = model
        return model


def _lowpass_fir(cutoff_ratio: float, num_taps: int = 31) -> np.ndarray:
    """Build a normalized Blackman-windowed sinc low-pass FIR filter."""
    n = np.arange(num_taps) - (num_taps - 1) / 2.0
    kernel = np.sinc(2.0 * cutoff_ratio * n) * np.blackman(num_taps)
    kernel_sum = np.sum(kernel)
    return (kernel / kernel_sum).astype(np.float32) if kernel_sum != 0 else kernel.astype(np.float32)


def _resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """
    Resample mono float32 audio with anti-aliasing when downsampling.
    Pure NumPy (no extra native audio library required).
    """
    if orig_sr == target_sr or len(samples) == 0:
        return samples

    signal = samples.astype(np.float32, copy=False)

    # Apply a low-pass filter below the new Nyquist frequency before
    # downsampling (e.g. 48 kHz -> 16 kHz) to prevent aliasing artifacts.
    if target_sr < orig_sr and len(signal) >= 32:
        cutoff_ratio = min(0.45 * (target_sr / orig_sr), 0.45)
        kernel = _lowpass_fir(cutoff_ratio, num_taps=31)
        signal = np.convolve(signal, kernel, mode="same").astype(np.float32)

    duration = len(signal) / orig_sr
    target_len = max(1, int(round(duration * target_sr)))
    orig_indices = np.linspace(0, len(signal) - 1, num=len(signal))
    target_indices = np.linspace(0, len(signal) - 1, num=target_len)
    return np.interp(target_indices, orig_indices, signal).astype(np.float32)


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
        # Biases Whisper's decoding toward candidate vocabulary (skills/tools).
        # Keep short and single-line — dumping raw multi-line resume text into
        # initial_prompt hurts Whisper's logprob and causes repetition loops.
        sanitized_prompt = " ".join(initial_prompt.split())
        self._initial_prompt = sanitized_prompt[:180]
        # Reused across sessions in the same worker process.
        self._model = _get_cached_model(model_size, device=device, compute_type=compute_type)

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

        if num_channels > 1:
            audio_np = audio_np.reshape(-1, num_channels).mean(axis=1)

        if incoming_sample_rate != WHISPER_SAMPLE_RATE:
            audio_np = _resample_audio(
                audio_np, incoming_sample_rate, WHISPER_SAMPLE_RATE
            )

        rms = float(np.sqrt(np.mean(audio_np ** 2))) if len(audio_np) > 0 else 0.0
        peak = float(np.max(np.abs(audio_np))) if len(audio_np) > 0 else 0.0

        print(
            f"[FasterWhisperSTT] incoming audio: sr={incoming_sample_rate}->{WHISPER_SAMPLE_RATE}, "
            f"ch={num_channels}, samples={len(audio_np)}, rms={rms:.4f}, peak={peak:.4f}"
        )

        lang = language or self._language

        # Skip near-silent clips instead of letting Whisper hallucinate on noise.
        if len(audio_np) == 0 or rms < 0.002:
            print("[FasterWhisperSTT] skipped near-silent clip")
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[stt.SpeechData(text="", language=lang)],
            )

        def _transcribe():
            segments, _ = self._model.transcribe(
                audio_np,
                language=lang,
                initial_prompt=self._initial_prompt or None,
                # Fixed temperature=0.0 prevents slow 0.0->1.0 fallback loops
                # and stops high-temperature repetition hallucinations.
                temperature=0.0,
                beam_size=5,
                condition_on_previous_text=False,
                # Slightly more forgiving thresholds so quiet or accented
                # speech on Whisper `base` isn't silently thrown away.
                no_speech_threshold=0.7,
                log_prob_threshold=-1.8,
            )

            kept_text = []
            for seg in segments:
                is_low_confidence = (
                    seg.no_speech_prob > 0.7 or seg.avg_logprob < -1.8
                )
                status = "DROP" if is_low_confidence else "KEEP"
                print(
                    f"[FasterWhisperSTT] {status} text={seg.text.strip()!r} "
                    f"(no_speech={seg.no_speech_prob:.2f}, logprob={seg.avg_logprob:.2f})"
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