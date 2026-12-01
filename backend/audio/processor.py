"""Audio synchronization, 85Hz high-pass EQ, target dBFS leveling, and fades."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


def _load_audio_mono(src_path: Path) -> tuple[np.ndarray, int]:
    """Load WAV/FLAC/OGG via soundfile, falling back to FFmpeg for MP3/M4A."""
    try:
        samples, sr = sf.read(str(src_path), dtype="float32", always_2d=False)
        if samples.ndim == 2:
            samples = samples.mean(axis=1)
        return samples, int(sr)
    except Exception:
        sr = 44100
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(src_path),
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                str(sr),
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(f"Failed to decode audio {src_path}: {proc.stderr.decode(errors='ignore')}")
        samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        return samples, sr


def apply_highpass_eq(samples: np.ndarray, sr: int, cutoff_hz: float = 85.0) -> np.ndarray:
    """Apply a zero-phase 4th-order Butterworth high-pass filter to clear sub-bass mud."""
    if samples.size < 32 or cutoff_hz <= 0 or cutoff_hz >= sr * 0.45:
        return samples
    sos = butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return sosfiltfilt(sos, samples).astype(np.float32)


def trim_leading_silence(samples: np.ndarray, sr: int, threshold_ratio: float = 0.05) -> np.ndarray:
    """Trim leading near-silence so transient impacts fire immediately."""
    peak = float(np.max(np.abs(samples)))
    if peak <= 1e-6:
        return samples
    above = np.flatnonzero(np.abs(samples) >= peak * threshold_ratio)
    if above.size == 0:
        return samples
    start = max(0, int(above[0]) - int(0.005 * sr))
    return samples[start:]


def find_envelope_peak_sec(samples: np.ndarray, sr: int, win_ms: float = 20.0) -> float:
    """Find the timestamp (seconds) of the loudest RMS energy window in ``samples``."""
    win = max(1, int(round((win_ms / 1000.0) * sr)))
    if samples.size <= win:
        return 0.0
    sq = samples.astype(np.float32) ** 2
    kernel = np.ones(win, dtype=np.float32) / float(win)
    rms_sq = np.convolve(sq, kernel, mode="same")
    peak_idx = int(np.argmax(rms_sq))
    return round(peak_idx / float(sr), 4)


def prepare_event_audio(
    src_wav: str | Path,
    dst_wav: str | Path,
    target_duration_sec: float,
    target_db: float | None = None,
    gain: float = 0.85,
    fade_in_ms: float = 50.0,
    fade_out_ms: float = 60.0,
    trim_silence: bool = True,
    highpass_hz: float | None = None,
    align_end: bool = False,
    pitch_semitones: float = 0.0,
) -> tuple[Path, float]:
    """Process event WAV with optional HPF EQ, pitch variation, target dBFS leveling, and crossfades."""
    samples, sr = _load_audio_mono(Path(src_wav))
    if samples.size == 0:
        raise ValueError(f"Empty audio file: {src_wav}")

    if trim_silence:
        samples = trim_leading_silence(samples, sr)

    if abs(pitch_semitones) > 0.05 and samples.size > 16:
        rate = 2.0 ** (pitch_semitones / 12.0)
        new_n = max(16, int(round(samples.size / rate)))
        samples = np.interp(
            np.linspace(0.0, samples.size - 1, new_n),
            np.arange(samples.size),
            samples,
        ).astype(np.float32)

    if highpass_hz is not None and highpass_hz > 0:
        samples = apply_highpass_eq(samples, sr, cutoff_hz=highpass_hz)

    target_n = max(1, int(round(target_duration_sec * sr)))
    if samples.size < target_n:
        if samples.size >= int(1.5 * sr):
            reps = int(np.ceil(target_n / samples.size))
            samples = np.tile(samples, reps)[:target_n]
        else:
            padded = np.zeros(target_n, dtype=np.float32)
            if align_end:
                padded[-samples.size :] = samples
            else:
                padded[: samples.size] = samples
            samples = padded
    else:
        # For risers, take the final climax segment ending on the cut frame
        samples = samples[-target_n:] if align_end else samples[:target_n]

    in_n = min(target_n // 2, int(round((fade_in_ms / 1000.0) * sr)))
    out_n = min(target_n // 2, int(round((fade_out_ms / 1000.0) * sr)))
    if in_n > 0:
        samples[:in_n] *= np.linspace(0.0, 1.0, in_n, dtype=np.float32)
    if out_n > 0:
        samples[-out_n:] *= np.linspace(1.0, 0.0, out_n, dtype=np.float32)

    peak = float(np.max(np.abs(samples)))
    if peak > 1e-6:
        if target_db is not None:
            linear_amp = min(0.95, 10.0 ** (target_db / 20.0))
        else:
            linear_amp = min(0.95, max(0.05, gain))
        samples = (samples / peak) * linear_amp

    peak_offset_sec = find_envelope_peak_sec(samples, sr)

    out_path = Path(dst_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), samples, sr, subtype="PCM_16")
    return out_path, peak_offset_sec
