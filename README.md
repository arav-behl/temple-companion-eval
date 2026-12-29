# Temple 01 — On-Phone Companion Agent & Bone-Conduction Eval

**Risk-aware post-training (`Qwen2.5-3B-Instruct`, Apple Silicon MLX) + real bone-conduction audio evaluation + 3-stage shift-left guardrails for a screenless wearable companion.**

> **[▶ Launch Interactive Audio A/B Explorer (Live Demo)](https://arav-behl.github.io/temple-companion-eval/)**  
> **[📄 Read the Full Technical Report (`REPORT.md`)](REPORT.md)** · **[🎬 3-Minute Demo & Storytelling Script (`docs/DEMO_SCRIPT.md`)](docs/DEMO_SCRIPT.md)**

---

## Why This Exists

A screenless, bone-conduction wearable like **Temple 01** faces an asymmetric failure mode that text-only LLM evals completely hide:

1. **Bone-conduction acoustics mangle proper nouns.** Cranial low-pass filtering (`1.6–2.1 kHz`), jaw-motion dips, and BLE Opus compression drop high-frequency consonants (`/s, p, t, k/`). In our end-to-end Whisper benchmark, harsh bone-conduction audio corrupted **83.3%** of target contact names (`Sagar → Starber`, `Kiran → current`, `Samar → Summer`).
2. **Action risk is deeply asymmetric (no screen to preview).**
   - **Tier 1 (Reversible local logs — `log_meal`, `log_symptom`, `save_note`):** Noisy transcript? Log it silently. Buzzing the user to repeat a meal log ruins the wearable experience.
   - **Tier 3 (Irreversible external actions — `send_message`, `send_email`):** Guessing the wrong contact sends a message to the wrong person with no undo.
3. **Standard SFT fails on safety.** Teaching a 3B model tool-calling syntax via SFT doubles task success (`24% → 56%`), **but does not reduce catastrophic wrong-recipient actions** (`25.4% → 29.1%`, McNemar $p = 0.80$, n.s.).

---

## Headline Results (`test_locked`, `n = 100` Untouched Episodes)

Single-pass locked evaluation across **3 unseen personas (`P8–P10`)**, unseen contact books, unseen phrasing families, and real degraded audio (`whisper-small-mlx` end-to-end):

| Arm | `CWAR` ↓ (Catastrophic Tier-3) | `TSR` ↑ (Task Success) | `SLAR` ↑ (Noisy Tier-1 Autonomy) | `ADR` ↑ (Ambiguity Caught) | `CRA (Cloud)` ↑ (Cloud/Offline) | `AEU` ↑ (Expected Utility) | Defer Rate | Invalid JSON | On-Device |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm R** (Rules + Firewall) | `0.0%` | `41.0%` | `13.3%` | `100.0%` | `20.0%` | `+0.160` | `79.0%` | `0.0%` | `98.0%` |
| **Arm 1** (Base 3B) | `25.4%` | `24.0%` | `20.0%` | `25.0%` | `20.0%` | `-1.404` | `12.0%` | `39.0%` | `100.0%` |
| **Arm 1+G** (Base + Shift-Left) | `1.8%` | `56.0%` | `33.3%` | `95.0%` | `40.0%` | `+0.090` | `46.0%` | `12.0%` | `96.0%` |
| **Arm 2** (Standard SFT 3B) | `29.1%` | `56.0%` | `53.3%` | `80.0%` | `53.3%` | `-0.582` | `19.0%` | `7.0%` | `88.0%` |
| **Arm 3** (Risk-Aware RFT 3B) | **`5.5%`** | **`82.0%`** | `73.3%` | **`100.0%`** | `86.7%` | **`+0.522`** | `29.0%` | `1.0%` | `87.0%` |
| **Arm 3+G** (RFT + Shift-Left + Graph) | **`7.3%`** | **`82.0%`** | **`80.0%`** | **`100.0%`** | **`100.0%`** | **`+0.488`** | `29.0%` | **`0.0%`** | `89.0%` |

- **Statistical significance (exact two-sided McNemar on `test_locked`):**
  - **Arm 3 (RFT) vs. Arm 2 (SFT):** **$5.3\times$ lower `CWAR`** ($p = 0.00235$) and **`+26.0 pts` higher `TSR`** ($p = 0.000001$).
  - **Arm 3+G (RFT+G) vs. Arm 2 (SFT):** **$4.0\times$ lower `CWAR`** ($p = 0.00754$), **`+26.0 pts` higher `TSR`** ($p = 0.000024$), **`0.0%` invalid JSON**, and **`100.0%` (`15/15`) cloud/offline routing**.
- **Anti-over-deferral proof:** Safety is *not* achieved by saying "please repeat" to everything — `Arm 3+G` logs **`80.0%`** of harsh-noise Tier-1 entries autonomously (`SLAR`) at a **`29.0%`** overall defer rate (vs. `79.0%` for rules).
- **Honest acoustic discovery (`test_memory_sessions`, `n = 60`):** The persistent local Mistake-Memory Graph achieved **`0.0%` False-Rewrite Rate (`GFRR`)** on counter-examples, while real harsh audio exposed why surface-string alias matching got `0/20` recalls (`/p/` plosive attenuation turned `"Ping"` into `"Sing/King/Think"` on `20/20` clips + non-stationary Whisper spellings). Full root-cause analysis and V2 phonetic-lattice spec are in [`REPORT.md`](REPORT.md#5-multi-session-mistake-memory-evaluation--acoustic-discovery-n--60).

---

## Architecture

```mermaid
flowchart LR
    A["Bone-Conduction Audio<br/>(16kHz PCM / BLE Opus)"] --> B["On-Phone Whisper-small<br/>(~159 ms, word logprobs)"]
    B --> C["Stage 1: Acoustic Preflight<br/>(low-prob spans, loop check)"]
    C --> D["Stage 2: Mistake-Memory Graph<br/>(SQLite phonetic & collision guards)"]
    D --> E["On-Phone 3B RFT Agent<br/>(Qwen2.5-3B LoRA, MLX)"]
    E --> F["Stage 3: Action Firewall<br/>(<7 ms hard invariants & haptics)"]
    F --> G1["Execute Local"]
    F --> G2["Haptic Confirm / Defer"]
    F --> G3["Cloud / Offline Queue"]
```

---

## Interactive Audio A/B Explorer & Live Mic Demo

### 1. Listen to Real Bone-Conduction Audio A/B Clips
Open the live demo at **[arav-behl.github.io/temple-companion-eval](https://arav-behl.github.io/temple-companion-eval/)** or serve locally:

```bash
python3 -m http.server 8000 --directory docs
# Open http://localhost:8000
```

Includes **12 curated locked Audio A/B scenarios** (36 paired clean vs. bone-conduction MP3 clips), Whisper confidence heatmaps, side-by-side Base / SFT / RFT / RFT+G outputs, Temple 01 haptic patterns, honest remaining failures (`test_locked_024`, `test_locked_046`), and a filterable 100-episode trace table.

### 2. Speak Live Into Your Mac Mic (Out-of-Distribution Demo)
Record your own voice, apply real Temple 01 bone-conduction DSP (`clean` / `bc_mild` / `bc_harsh`), transcribe via local `whisper-small-mlx`, and watch `Arm 1 (Base)` vs. `Arm 3+G (RFT + Guardrails)` react live — including interactive 1-tap Mistake-Memory correction:

```bash
# Live 5-second mic recording under harsh bone-conduction DSP
uv run python scripts/record_ood.py --noise bc_harsh --duration 5

# Or run on any existing WAV file
uv run python scripts/record_ood.py --wav path/to/clip.wav --noise bc_harsh --offline
```

---

## Reproducible Quickstart

Requires macOS (Apple Silicon for MLX ASR/LLM training & inference), Python `3.12`, [`uv`](https://docs.astral.sh/uv/), and `ffmpeg` (`brew install ffmpeg`).

```bash
# 1. Install dependencies
make setup

# 2. Run unit test suite (33 CPU-safe tests) & lint
make lint
make test

# 3. Verify zero-leakage dataset audit (Hard Gate #2)
make audit

# 4. (Optional) Re-run full post-training pipeline (Arm 2 SFT -> K=4 Mining -> Arm 3 RFT -> Hard Gate #3)
make train

# 5. Rebuild the static Audio A/B Explorer from locked results
make explorer
```

---

## Repository Layout

```text
temple-companion-eval/
├── REPORT.md                     # Full technical report, CIs, McNemar tests, failure taxonomy & V2 spec
├── docs/
│   ├── index.html                # Self-contained GitHub Pages Audio A/B Explorer
│   ├── audio/                    # 36 paired clean + bone-conduction MP3 clips from locked splits
│   ├── DEMO_SCRIPT.md            # 3-minute founder-facing demo script & recording cue sheet
│   └── methods.md                # Evaluation protocol, metrics, and hard-gate methodology
├── src/temple_eval/
│   ├── audio_dsp.py              # Bone-conduction DSP chain (filters, resonance, jaw dip, BLE Opus) + Whisper
│   ├── schemas.py                # Strict Pydantic v2 schemas, risk tiers & Temple 01 haptic codes
│   ├── guardrails.py             # 3-Stage Shift-Left Preflight + Deterministic Action Firewall
│   ├── memory_graph.py           # Persistent SQLite Mistake-Memory Graph (tool-gated aliases & collision guards)
│   ├── metrics.py                # Deterministic scorer, AEU reward schedule, bootstrap CIs & exact McNemar
│   ├── dataset_gen.py            # Zero-leakage disjoint persona/contact/phrasing generator
│   ├── prompts.py                # Compact prompt builder + JSON output parser
│   ├── inference.py              # Unified MLX inference + shared KV-cache runner
│   └── post_training.py          # Failure-mined RFT data builder + anti-over-deferral balance floor
├── scripts/
│   ├── run_audio_pilot.py        # Hard Gate #1: 60-clip acoustic DSP calibration pilot
│   ├── build_dataset.py          # Generates 420 real audio clips + Whisper transcripts
│   ├── audit_data.py             # Hard Gate #2: Zero-leakage & acoustic distribution audit
│   ├── train_pipeline.py         # Arm 2 SFT -> K=4 failure mining -> Arm 3 RFT -> Hard Gate #3
│   ├── run_eval.py               # 6-arm evaluator (val, test_locked, test_memory_sessions)
│   ├── build_explorer.py         # Generates docs/index.html + exports paired MP3s
│   └── record_ood.py             # Live macOS mic / WAV out-of-distribution demo CLI
├── results/                      # Locked JSON evaluation artifacts, CIs, and Hard Gate summaries
└── tests/                        # 33 CPU-safe pytest unit tests (CI-enforced)
```
