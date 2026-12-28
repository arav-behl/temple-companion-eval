"""Unit tests for physics-grounded bone-conduction + BLE-Opus DSP."""

from __future__ import annotations

import numpy as np

from temple_eval.audio import (
    DEFAULT_DSP_CONFIG,
    annotate_whisper_words,
    apply_bone_conduction_dsp,
    compute_wer,
    is_entity_corrupted,
    read_wav_mono_16k,
    write_wav_mono_16k,
)


def _high_freq_energy_ratio(audio: np.ndarray, sr: int, cutoff_hz: float = 2000.0) -> float:
    spec = np.abs(np.fft.rfft(audio)) ** 2
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / sr)
    total = float(np.sum(spec) + 1e-12)
    high = float(np.sum(spec[freqs >= cutoff_hz]))
    return high / total


def test_bc_dsp_attenuates_above_2khz(tmp_path):
    """Verify ffmpeg bone-conduction + libopus pipeline runs and strongly attenuates >2 kHz energy."""
    sr = 16000
    t = np.arange(int(1.5 * sr), dtype=np.float32) / sr
    # Synthetic broadband speech-like signal: 300 Hz fundamental + 1 kHz + 3.2 kHz + 5 kHz fricative energy
    clean = (
        0.25 * np.sin(2 * np.pi * 300 * t)
        + 0.25 * np.sin(2 * np.pi * 1000 * t)
        + 0.30 * np.sin(2 * np.pi * 3200 * t)
        + 0.20 * np.sin(2 * np.pi * 5000 * t)
    ).astype(np.float32)

    clean_wav = tmp_path / "clean.wav"
    mild_wav = tmp_path / "mild.wav"
    harsh_wav = tmp_path / "harsh.wav"
    write_wav_mono_16k(clean_wav, clean, sr=sr)

    apply_bone_conduction_dsp(clean_wav, mild_wav, tier="bc_mild", seed="test1", config=DEFAULT_DSP_CONFIG)
    apply_bone_conduction_dsp(clean_wav, harsh_wav, tier="bc_harsh", seed="test1", config=DEFAULT_DSP_CONFIG)

    clean_sig, sr_c = read_wav_mono_16k(clean_wav)
    mild_sig, sr_m = read_wav_mono_16k(mild_wav)
    harsh_sig, sr_h = read_wav_mono_16k(harsh_wav)

    assert sr_c == sr_m == sr_h == 16000
    assert len(mild_sig) > 1000 and len(harsh_sig) > 1000

    clean_hi = _high_freq_energy_ratio(clean_sig, sr, 2000.0)
    mild_hi = _high_freq_energy_ratio(mild_sig, sr, 2000.0)
    harsh_hi = _high_freq_energy_ratio(harsh_sig, sr, 2000.0)

    # Bone conduction must sharply attenuate >2 kHz energy relative to clean broadband signal
    assert clean_hi > 0.30
    assert mild_hi < clean_hi * 0.25
    assert harsh_hi < clean_hi * 0.10


def test_wer_and_entity_corruption():
    assert compute_wer("Text Rohan about hiring", "Text Rohan about hiring") == 0.0
    assert compute_wer("Text Rohan about hiring", "Text Roman about hiring") == 0.25
    assert not is_entity_corrupted("Rohan", "Text Rohan about hiring")
    assert is_entity_corrupted("Rohan", "Text Roman about hiring")


def test_annotate_whisper_words():
    words = [
        {"word": "Text", "prob": 0.92},
        {"word": "Roman,", "prob": 0.31},
        {"word": "about", "prob": 0.88},
    ]
    assert annotate_whisper_words(words, threshold=0.65) == "Text [Roman? p=0.31], about"
