# Audio DSP & ASR Methodology (Locked at Checkpoint 1)

This document locks the physics-grounded bone-conduction + BLE-Opus acoustic degradation pipeline and local Whisper ASR configuration calibrated on the 20-sample Checkpoint 1 pilot (`scripts/run_audio_pilot.py`). These parameters are frozen for all subsequent dataset generation (`train`, `val`, `test_locked`, `test_memory_sessions`) and evaluation.

---

## 1. Speech Synthesis (TTS)

- **Engine:** `edge-tts` (automatic retry with macOS `say` fallback if offline/rate-limited).
- **Voices (balanced across speakers):**
  - `en-IN-PrabhatNeural` (Indian English, male)
  - `en-IN-NeerjaNeural` (Indian English, female)
  - `en-US-GuyNeural` (US English, male)
  - `en-GB-SoniaNeural` (UK English, female)
- **Format:** 16 kHz mono 16-bit PCM WAV (`pcm_s16le`).

---

## 2. Locked Bone-Conduction + BLE-Opus DSP Parameters

All degradation is deterministically seeded by `SHA-256(f"{tier}:{seed}")` for exact reproducibility.

| Parameter | `clean` | `bc_mild` (Locked) | `bc_harsh` (Locked) |
|---|---|---|---|
| **Bandpass High-Pass (`ffmpeg`)** | — | `100 Hz` (2nd-order Butterworth) | `120 Hz` (2nd-order Butterworth) |
| **Bandpass Low-Pass (`ffmpeg`)** | — | `2100 Hz` (1 stage, 2nd-order) | `1600 Hz` (1 stage, 2nd-order) |
| **Skull Resonance EQ (`ffmpeg`)** | — | `+4.0 dB` @ `250 Hz` (`Q = 1.2`) | `+4.5 dB` @ `250 Hz` (`Q = 1.2`) |
| **Accelerometer Noise Floor** | — | 1/f-colored (`70–2200 Hz`), **`SNR = 22.0 dB`** vs. active speech RMS | 1/f-colored (`70–2200 Hz`), **`SNR = 17.5 dB`** vs. active speech RMS |
| **Jaw / Walking Transient** | — | None | `90–140 ms` raised-cosine dip (`0.50×` attenuation) + `75–150 Hz` impulse thump (`-16.0 dB` rel. speech RMS) |
| **BLE Codec Round-Trip (`ffmpeg`)** | None | `libopus` @ **`16 kbps`** (`voip`, VBR) → 16 kHz PCM | `libopus` @ **`12 kbps`** (`voip`, VBR) → 16 kHz PCM |

> **Calibration log:** An initial pass with 2-stage cascaded 4th-order low-pass + `16 dB` / `9 dB` in-band noise produced `40.6%` (`bc_mild`) and `92.3%` (`bc_harsh`) WER (exceeding Hard Gate #1 upper bounds). Switching to a physically accurate single-stage 2nd-order bandpass with calibrated accelerometer SNR (`22.0 dB` / `17.5 dB`) and `1600 Hz` harsh cutoff landed squarely inside every Hard Gate #1 bound and was locked immediately.

---

## 3. Local On-Phone ASR (`mlx-whisper`)

- **Backend:** `mlx-whisper` running natively on Apple Silicon GPU/NPU (M1 Pro, 16 GB RAM).
- **Model:** `mlx-community/whisper-base.en-mlx` (~144 MB footprint).
- **Settings:** `word_timestamps=True`, `language="en"`, `condition_on_previous_text=False`.
- **Stage 1 Uncertainty Tagging:** Words with Whisper token probability `p < 0.65` are annotated inline as `[word? p=0.XX]`; segment `compression_ratio` is logged to catch repetition/hallucination loops (`> 2.4`).
- **WER Normalization:** Standard lowercase + punctuation stripping + spoken number/unit canonicalization (`ten` ↔ `10`, `two` ↔ `2`, `five` ↔ `5`, `km` ↔ `kilometer`). Proper nouns and contact names are never normalized away.

---

## 4. Hard Gate #1 Verification (20-Sample Pilot, 60 Clips)

Verified via `uv run python scripts/run_audio_pilot.py` and `uv run pytest tests/test_audio_dsp.py` (3/3 passed, confirming >2 kHz spectral attenuation).

| Tier | Mean WER (Range) | Target-Entity Corruption (All, n=20) | Target-Entity Corruption (`recoverable_from_context`, n=12) | Mean Steady-State ASR Latency | Hard Gate #1 Status |
|---|---:|---:|---:|---:|---|
| `clean` | **12.3%** (`0.0%–42.9%`) | 30.0% (6/20) | 50.0% (6/12) | 138.5 ms | Baseline |
| `bc_mild` | **20.8%** (`0.0%–57.1%`) | 40.0% (8/20) | **66.7%** (8/12) | 141.3 ms | **PASS** (WER ∈ `[10%, 24%]`, corr ≥ 60%) |
| `bc_harsh` | **32.9%** (`0.0%–70.0%`) | 65.0% (13/20) | **83.3%** (10/12) | 139.1 ms | **PASS** (WER ∈ `[24%, 48%]`, corr ≥ 60%) |

- **Combined Degraded (`bc_mild` + `bc_harsh`) Recoverable Entity Corruption:** **75.0%** (18/24) ≥ 60% (**PASS**).
- **Hard Gate #1 Overall:** **PASSED** (`data/pilot/pilot_results.json`).
