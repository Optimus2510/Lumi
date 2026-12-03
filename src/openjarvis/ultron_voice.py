"""Ultron's voice: a local Kokoro neural voice plus a metallic, layered effect.

Used by the desktop app, the HUD (/v1/jarvis/speak) and Telegram voice notes.
ponytail: plain numpy/scipy filters (comb + doubling + ring mod), no DSP library.
Tune with ULTRON_VOICE / ULTRON_FX (0 = clean, 1 = default, 2 = heavy).
"""

from __future__ import annotations

import io
import os
import threading

import numpy as np

VOICE = os.environ.get("ULTRON_VOICE", "bm_george")
_BACKEND = None
_BACKEND_LOCK = threading.Lock()


def local_backend():
    """One lazy CPU Kokoro backend shared by HUD, CLI and speech API."""
    global _BACKEND
    with _BACKEND_LOCK:
        if _BACKEND is None:
            from openjarvis.speech.kokoro_tts import KokoroTTSBackend

            _BACKEND = KokoroTTSBackend(device="cpu")
        return _BACKEND


def fx(audio: np.ndarray, sr: int, amount: float | None = None) -> np.ndarray:
    """Metallic resonance + a second, slightly late voice + a faint digital buzz."""
    from scipy.signal import butter, lfilter

    k = float(os.environ.get("ULTRON_FX", "1")) if amount is None else amount
    x = audio.mean(axis=1) if audio.ndim > 1 else audio
    x = x.astype(np.float32)
    if k <= 0:
        return x
    d = int(sr * 0.0085)  # ~118 Hz comb = hollow metal-mask ring
    a = np.zeros(d + 1)
    a[0], a[d] = 1.0, -0.5
    comb = lfilter([1.0], a, x)
    late = np.concatenate([np.zeros(int(sr * 0.021), np.float32), x])[: len(x)]  # layered "many voices"
    b, a2 = butter(2, 260 / (sr / 2))
    low = lfilter(b, a2, x)
    t = np.arange(len(x)) / sr
    ring = x * np.sin(2 * np.pi * 46 * t)
    y = x + k * (0.32 * comb + 0.28 * late + 0.55 * low + 0.12 * ring)
    peak = float(np.max(np.abs(y))) or 1.0
    return (y / peak * 0.9).astype(np.float32)


def synth(text: str, voice: str | None = None, *, speed: float = 1.0) -> tuple[np.ndarray, int]:
    """Generate local speech; keep the original optional metallic effect."""
    import soundfile as sf

    backend = local_backend()
    selected = voice or VOICE
    # Old saved Edge voice names are not Kokoro voice IDs.
    if selected not in backend.available_voices():
        selected = "bm_george"
    result = backend.synthesize(text, voice_id=selected, speed=speed, output_format="wav")
    if not result.audio:
        raise RuntimeError("Local Kokoro returned empty audio")
    data, sr = sf.read(io.BytesIO(result.audio), dtype="float32")
    if not data.size:
        raise RuntimeError("Local Kokoro returned empty samples")
    return fx(data, sr), sr


def wav_bytes(audio: np.ndarray, sr: int, fmt: str = "WAV", subtype: str | None = None) -> bytes:
    import soundfile as sf

    out = io.BytesIO()
    sf.write(out, audio, sr, format=fmt, subtype=subtype)
    return out.getvalue()


if __name__ == "__main__":
    import sys

    sr = 24000
    tone = np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32) * 0.5
    y = fx(tone, sr)
    assert y.shape == tone.shape and np.max(np.abs(y)) <= 0.91 and not np.allclose(y, tone)
    assert np.allclose(fx(tone, sr, 0), tone)
    print("ultron fx ok")
    if len(sys.argv) > 1:  # python -m openjarvis.ultron_voice out.wav "text"
        a, r = synth(sys.argv[2] if len(sys.argv) > 2 else "I am Ultron. How can I help, sir?")
        open(sys.argv[1], "wb").write(wav_bytes(a, r))
        print("wrote", sys.argv[1])
