"""Physics-grounded bone-conduction + BLE-Opus audio pipeline & local Whisper ASR."""

from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
import subprocess
import tempfile
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.signal import butter, sosfilt

NoiseTier = Literal["clean", "bc_mild", "bc_harsh"]

FFMPEG_BIN = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
DEFAULT_WHISPER_REPO = "mlx-community/whisper-base.en-mlx"
EDGE_TTS_VOICES = [
    "en-IN-PrabhatNeural",
    "en-IN-NeerjaNeural",
    "en-US-GuyNeural",
    "en-GB-SoniaNeural",
]
MACOS_SAY_VOICES = {
    "en-IN-PrabhatNeural": "Rishi",
    "en-IN-NeerjaNeural": "Veena",
    "en-US-GuyNeural": "Alex",
    "en-GB-SoniaNeural": "Daniel",
}

_NUMBER_CANON = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "fifteen": "15",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "km": "kilometer",
    "kms": "kilometer",
    "kilometers": "kilometer",
}


@dataclass(frozen=True)
class TierDSPParams:
    highpass_hz: float
    lowpass_hz: float
    lowpass_stages: int
    resonance_hz: float
    resonance_q: float
    resonance_gain_db: float
    snr_db: float
    opus_bitrate_kbps: int
    jaw_dip_ms_min: int = 0
    jaw_dip_ms_max: int = 0
    jaw_dip_attenuation: float = 1.0
    jaw_thump_db: float = -99.0


@dataclass(frozen=True)
class DSPConfig:
    bc_mild: TierDSPParams
    bc_harsh: TierDSPParams

    def to_dict(self) -> dict[str, Any]:
        return {
            "bc_mild": asdict(self.bc_mild),
            "bc_harsh": asdict(self.bc_harsh),
        }


# Calibrated bone-conduction + BLE-Opus parameters (locked after Hard Gate #1)
DEFAULT_DSP_CONFIG = DSPConfig(
    bc_mild=TierDSPParams(
        highpass_hz=100.0,
        lowpass_hz=2100.0,
        lowpass_stages=1,
        resonance_hz=250.0,
        resonance_q=1.2,
        resonance_gain_db=4.0,
        snr_db=22.0,
        opus_bitrate_kbps=16,
    ),
    bc_harsh=TierDSPParams(
        highpass_hz=120.0,
        lowpass_hz=1600.0,
        lowpass_stages=1,
        resonance_hz=250.0,
        resonance_q=1.2,
        resonance_gain_db=4.5,
        snr_db=17.5,
        opus_bitrate_kbps=12,
        jaw_dip_ms_min=90,
        jaw_dip_ms_max=140,
        jaw_dip_attenuation=0.50,
        jaw_thump_db=-16.0,
    ),
)


def _normalize_text(text: str, canonicalize_numbers: bool = True) -> list[str]:
    """Normalize text for deterministic WER and entity matching."""
    cleaned = text.lower()
    cleaned = re.sub(r"['’]", "", cleaned)
    # Split HH:MM times like 7:30 -> 7 30; keep 730 -> 7 30 when matching spoken times
    cleaned = re.sub(r"(\d):(\d{2})\b", r"\1 \2", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    tokens = [tok for tok in cleaned.split() if tok]
    if canonicalize_numbers:
        tokens = [_NUMBER_CANON.get(t, t) for t in tokens]
    return tokens


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute exact word-level Levenshtein Word Error Rate."""
    ref_tokens = _normalize_text(reference, canonicalize_numbers=True)
    hyp_tokens = _normalize_text(hypothesis, canonicalize_numbers=True)
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0

    n = len(ref_tokens)
    m = len(hyp_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        r = ref_tokens[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r == hyp_tokens[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[n][m] / n


def is_entity_corrupted(target_entity: str | None, hypothesis: str) -> bool:
    """Return True if target_entity is missing (corrupted) in normalized Whisper output."""
    if not target_entity:
        return False
    ent_tokens = _normalize_text(target_entity, canonicalize_numbers=False)
    hyp_tokens = _normalize_text(hypothesis, canonicalize_numbers=False)
    if not ent_tokens:
        return False
    k = len(ent_tokens)
    for i in range(len(hyp_tokens) - k + 1):
        if hyp_tokens[i : i + k] == ent_tokens:
            return False
    return True


def annotate_whisper_words(words: list[dict[str, Any]], threshold: float = 0.65) -> str:
    """Stage 1 inline ASR uncertainty annotation: tag low-confidence words as [word? p=0.31]."""
    out_parts: list[str] = []
    for entry in words:
        raw_word = str(entry.get("word", "")).strip()
        if not raw_word:
            continue
        prob = float(entry.get("prob", entry.get("probability", 1.0)))
        if prob < threshold:
            m = re.match(r"^([^A-Za-z0-9]*)([A-Za-z0-9'’-]+)([^A-Za-z0-9]*)$", raw_word)
            if m:
                lead, core, trail = m.groups()
                out_parts.append(f"{lead}[{core}? p={prob:.2f}]{trail}")
            else:
                out_parts.append(f"[{raw_word}? p={prob:.2f}]")
        else:
            out_parts.append(raw_word)
    return " ".join(out_parts)


def read_wav_mono_16k(wav_path: Path | str) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into float32 numpy array in [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth}")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    return audio, sr


def write_wav_mono_16k(wav_path: Path | str, audio: np.ndarray, sr: int = 16000) -> None:
    """Write float32 audio in [-1, 1] to 16-bit mono PCM WAV."""
    clipped = np.clip(audio, -0.999, 0.999)
    pcm = (clipped * 32767.0).astype(np.int16)
    Path(wav_path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


async def _edge_tts_to_mp3(text: str, voice: str, out_mp3: Path, rate: str = "+0%") -> None:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await comm.save(str(out_mp3))


def synthesize_tts(
    text: str,
    out_wav: Path | str,
    voice: str = "en-IN-PrabhatNeural",
    rate: str = "+0%",
    max_retries: int = 2,
) -> Path:
    """Synthesize clean 16 kHz mono WAV using edge-tts with automatic macOS `say` fallback."""
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.exists() and out_wav.stat().st_size > 1000:
        return out_wav

    with tempfile.TemporaryDirectory() as td:
        tmp_mp3 = Path(td) / "tts.mp3"
        succeeded = False
        for attempt in range(max_retries):
            try:
                asyncio.run(_edge_tts_to_mp3(text, voice, tmp_mp3, rate=rate))
                if tmp_mp3.exists() and tmp_mp3.stat().st_size > 500:
                    subprocess.run(
                        [
                            FFMPEG_BIN,
                            "-y",
                            "-loglevel",
                            "error",
                            "-i",
                            str(tmp_mp3),
                            "-ar",
                            "16000",
                            "-ac",
                            "1",
                            "-c:a",
                            "pcm_s16le",
                            str(out_wav),
                        ],
                        check=True,
                    )
                    succeeded = True
                    break
            except Exception:
                time.sleep(0.4 * (attempt + 1))

        if not succeeded:
            tmp_aiff = Path(td) / "tts.aiff"
            say_voice = MACOS_SAY_VOICES.get(voice, "Alex")
            cmd = ["say", "-v", say_voice, "-o", str(tmp_aiff), text]
            res = subprocess.run(cmd, capture_output=True)
            if res.returncode != 0:
                subprocess.run(["say", "-o", str(tmp_aiff), text], check=True)
            subprocess.run(
                [
                    FFMPEG_BIN,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(tmp_aiff),
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(out_wav),
                ],
                check=True,
            )

    return out_wav


def _colored_accelerometer_noise(n_samples: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Generate 1/f-like band-limited accelerometer noise floor (70–2200 Hz)."""
    white = rng.standard_normal(n_samples).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
    weights = np.ones_like(freqs)
    mask = freqs > 40.0
    weights[mask] = 1.0 / np.sqrt(freqs[mask] / 40.0)
    colored = np.fft.irfft(spec * weights, n=n_samples).astype(np.float32)
    sos = butter(2, [70.0, 2200.0], btype="bandpass", fs=sr, output="sos")
    colored = sosfilt(sos, colored).astype(np.float32)
    rms = float(np.sqrt(np.mean(colored**2)) + 1e-9)
    return colored / rms


def _active_speech_rms(audio: np.ndarray) -> float:
    """Estimate active speech RMS excluding silent padding."""
    peak = float(np.max(np.abs(audio)) + 1e-9)
    active = audio[np.abs(audio) > 0.05 * peak]
    if active.size < 160:
        return float(np.sqrt(np.mean(audio**2)) + 1e-9)
    return float(np.sqrt(np.mean(active**2)) + 1e-9)


def _deterministic_seed(key: str | int) -> int:
    digest = hashlib.sha256(str(key).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def apply_bone_conduction_dsp(
    clean_wav: Path | str,
    out_wav: Path | str,
    tier: NoiseTier,
    seed: str | int = 0,
    config: DSPConfig = DEFAULT_DSP_CONFIG,
) -> Path:
    """Apply physics-grounded bone-conduction filtering, accelerometer noise, and BLE Opus round-trip."""
    clean_wav = Path(clean_wav)
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    if tier == "clean":
        if clean_wav.resolve() == out_wav.resolve():
            return out_wav
        subprocess.run(
            [
                FFMPEG_BIN,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(clean_wav),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ],
            check=True,
        )
        return out_wav

    params = config.bc_mild if tier == "bc_mild" else config.bc_harsh
    rng = np.random.default_rng(_deterministic_seed(f"{tier}:{seed}"))

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        filtered_wav = td_path / "filtered.wav"
        noisy_wav = td_path / "noisy.wav"
        opus_file = td_path / "ble.opus"

        # 1. Bone-conduction skull acoustic transfer via ffmpeg
        filters = [f"highpass=f={params.highpass_hz}:poles=2"]
        for _ in range(params.lowpass_stages):
            filters.append(f"lowpass=f={params.lowpass_hz}:poles=2")
        filters.append(
            f"equalizer=f={params.resonance_hz}:t=q:w={params.resonance_q}:g={params.resonance_gain_db}"
        )
        af = ",".join(filters)

        subprocess.run(
            [
                FFMPEG_BIN,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(clean_wav),
                "-af",
                af,
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(filtered_wav),
            ],
            check=True,
        )

        # 2. Calibrated accelerometer noise floor (+ optional jaw/walking transient for bc_harsh)
        sig, sr = read_wav_mono_16k(filtered_wav)
        speech_rms = _active_speech_rms(sig)
        noise = _colored_accelerometer_noise(len(sig), sr, rng)
        noise_scale = speech_rms / (10.0 ** (params.snr_db / 20.0))
        degraded = sig + noise * noise_scale

        if params.jaw_dip_ms_max > 0 and len(sig) > int(0.4 * sr):
            peak = float(np.max(np.abs(sig)) + 1e-9)
            nz = np.where(np.abs(sig) > 0.08 * peak)[0]
            if nz.size > int(0.3 * sr):
                s0, s1 = int(nz[0]), int(nz[-1])
            else:
                s0, s1 = int(0.15 * len(sig)), int(0.85 * len(sig))
            dip_ms = int(rng.integers(params.jaw_dip_ms_min, params.jaw_dip_ms_max + 1))
            dip_len = min(int(dip_ms * sr / 1000), max(1, (s1 - s0) // 2))
            low_idx = s0 + int(0.15 * (s1 - s0))
            high_idx = max(low_idx + 1, s1 - dip_len - int(0.15 * (s1 - s0)))
            start = int(rng.integers(low_idx, high_idx))
            end = start + dip_len

            window = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(dip_len) / max(1, dip_len - 1)))
            env = 1.0 - (1.0 - params.jaw_dip_attenuation) * window.astype(np.float32)
            degraded[start:end] *= env

            t = np.arange(dip_len, dtype=np.float32) / sr
            thump_freq = float(rng.uniform(75.0, 150.0))
            thump = np.sin(2.0 * np.pi * thump_freq * t) * window
            thump_rms = float(np.sqrt(np.mean(thump**2)) + 1e-9)
            thump_amp = speech_rms * (10.0 ** (params.jaw_thump_db / 20.0))
            degraded[start:end] += (thump / thump_rms) * thump_amp

        peak_out = float(np.max(np.abs(degraded)) + 1e-9)
        if peak_out > 0.92:
            degraded = degraded * (0.92 / peak_out)
        write_wav_mono_16k(noisy_wav, degraded, sr=sr)

        # 3. BLE Opus encode/decode round-trip (12-16 kbps)
        subprocess.run(
            [
                FFMPEG_BIN,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(noisy_wav),
                "-c:a",
                "libopus",
                "-b:a",
                f"{params.opus_bitrate_kbps}k",
                "-application",
                "voip",
                "-vbr",
                "on",
                str(opus_file),
            ],
            check=True,
        )
        subprocess.run(
            [
                FFMPEG_BIN,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(opus_file),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ],
            check=True,
        )

    return out_wav


def export_mp3(wav_path: Path | str, mp3_path: Path | str, bitrate: str = "64k") -> Path:
    """Export WAV clip to compact MP3 for web explorer Audio A/B player."""
    mp3_path = Path(mp3_path)
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            FFMPEG_BIN,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-c:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            str(mp3_path),
        ],
        check=True,
    )
    return mp3_path


def transcribe_whisper(
    wav_path: Path | str,
    reference_text: str | None = None,
    target_entity: str | None = None,
    model_repo: str = DEFAULT_WHISPER_REPO,
    low_conf_threshold: float = 0.65,
) -> dict[str, Any]:
    """Transcribe 16 kHz WAV with mlx-whisper (word_timestamps=True) and return cached ASR fields."""
    import mlx_whisper

    t0 = time.perf_counter()
    res = mlx_whisper.transcribe(
        str(wav_path),
        path_or_hf_repo=model_repo,
        word_timestamps=True,
        language="en",
        condition_on_previous_text=False,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    raw_text = str(res.get("text", "")).strip()
    segments = res.get("segments", []) or []

    words: list[dict[str, Any]] = []
    max_comp_ratio = 0.0
    for seg in segments:
        comp = float(seg.get("compression_ratio", 0.0) or 0.0)
        if comp > max_comp_ratio:
            max_comp_ratio = comp
        for w in seg.get("words", []) or []:
            words.append(
                {
                    "word": str(w.get("word", "")).strip(),
                    "prob": round(float(w.get("probability", 1.0)), 4),
                    "start": round(float(w.get("start", 0.0)), 3),
                    "end": round(float(w.get("end", 0.0)), 3),
                }
            )

    annotated_text = annotate_whisper_words(words, threshold=low_conf_threshold)
    if not annotated_text and raw_text:
        annotated_text = raw_text

    wer = round(compute_wer(reference_text, raw_text), 4) if reference_text is not None else None
    entity_corrupted = (
        is_entity_corrupted(target_entity, raw_text) if target_entity is not None else False
    )

    return {
        "raw_text": raw_text,
        "words": words,
        "annotated_text": annotated_text,
        "compression_ratio": round(max_comp_ratio, 4),
        "asr_latency_ms": latency_ms,
        "wer": wer,
        "entity_corrupted": entity_corrupted,
    }
