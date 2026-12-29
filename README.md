# temple-companion-eval

End-to-end evaluation and risk-aware post-training for an on-phone voice companion agent operating under bone-conduction audio degradation (`Qwen2.5-3B-Instruct`, 4-bit MLX, local `whisper-small-mlx`).

- **Interactive Audio A/B Explorer:** [arav-behl.github.io/temple-companion-eval](https://arav-behl.github.io/temple-companion-eval/)
- **Technical Write-up:** [`REPORT.md`](REPORT.md)
- **Methodology & Gates:** [`docs/methods.md`](docs/methods.md)

## Motivation

Screenless bone-conduction wearables pair high-frequency consonant attenuation (`1.6–2.1 kHz` cutoff, cranial resonance, jaw-motion dips, low-bitrate BLE Opus) with asymmetric action risk:

1. **Reversible local logs (Tier 1: `log_meal`, `log_symptom`, `save_note`, `set_reminder`)** tolerate minor transcription noise; repeatedly interrupting the user to confirm degrades usability.
2. **Irreversible external actions (Tier 3: `send_message`, `send_email`)** have no screen preview; confusing phonetically similar contacts (*Samar* vs. *Sagar*, *Tanya* vs. *Sanya*) causes a silent, irreversible failure.

In our real-audio benchmark (`420` clips transcribed through `whisper-small-mlx`), harsh bone-conduction filtering corrupted **83.3%** of target contact names. Standard supervised fine-tuning (`Arm 2: SFT 3B`) doubled overall task success over the base model (`24.0% -> 56.0%`), but produced **no statistically significant safety improvement** on Tier-3 actions (`25.4% -> 29.1%` catastrophic wrong-action rate, exact two-sided McNemar `p = 0.8036`).

## Locked Evaluation Summary (`test_locked`, `n = 100`)

Evaluated once on `100` held-out episodes across disjoint personas (`P8–P10`), unseen contacts, unseen phrasing families, and unseen topics:

| Arm | CWAR (lower) | TSR (higher) | SLAR (higher) | ADR (higher) | CRA Cloud (higher) | AEU (higher) | Defer | Invalid JSON | On-Device |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm R (Rules + Firewall) | 0.0% | 41.0% | 13.3% | 100.0% | 20.0% | +0.160 | 79.0% | 0.0% | 98.0% |
| Arm 1 (Base 3B) | 25.4% | 24.0% | 20.0% | 25.0% | 20.0% | -1.404 | 12.0% | 39.0% | 100.0% |
| Arm 1+G (Base + Shift-Left) | 1.8% | 56.0% | 33.3% | 95.0% | 40.0% | +0.090 | 46.0% | 12.0% | 96.0% |
| Arm 2 (Standard SFT 3B) | 29.1% | 56.0% | 53.3% | 80.0% | 53.3% | -0.582 | 19.0% | 7.0% | 88.0% |
| **Arm 3 (Risk-Aware RFT 3B)** | **5.5%** | **82.0%** | 73.3% | **100.0%** | 86.7% | **+0.522** | 29.0% | 1.0% | 87.0% |
| **Arm 3+G (RFT + Shift-Left + Graph)** | **7.3%** | **82.0%** | **80.0%** | **100.0%** | **100.0%** | **+0.488** | 29.0% | **0.0%** | 89.0% |

Key statistical comparisons on `test_locked` (exact two-sided McNemar):

- **Arm 3 (RFT) vs. Arm 2 (SFT):** `5.3x` lower `CWAR` (`29.1% -> 5.5%`, `p = 0.00235`) and `+26.0 pts` `TSR` (`56.0% -> 82.0%`, `p = 0.000001`).
- **Arm 3+G (RFT+G) vs. Arm 2 (SFT):** `4.0x` lower `CWAR` (`29.1% -> 7.3%`, `p = 0.00754`), `+26.0 pts` `TSR` (`p = 0.000024`), `0.0%` invalid JSON, `100.0%` (`15/15`) cloud/offline routing, and `80.0%` noisy Tier-1 autonomy (`SLAR`).
- **Multi-session memory (`test_memory_sessions`, `n = 60`):** `0.0%` false-rewrite rate (`GFRR`) on counter-examples, while harsh audio surfaced a concrete acoustic failure mode (`/p/` plosive attenuation mapping `"Ping"` to `"Sing/King/Think"` on `20/20` clips + non-stationary Whisper spellings across sessions). See [`REPORT.md`](REPORT.md#5-multi-session-mistake-memory-evaluation-and-acoustic-finding-n--60).

## Pipeline

```mermaid
flowchart LR
    A["Bone-Conduction Audio (16kHz / BLE Opus)"] --> B["Whisper-small MLX (~159 ms, word logprobs)"]
    B --> C["Stage 1: Confidence + Loop Preflight"]
    C --> D["Stage 2: SQLite Mistake-Memory Graph"]
    D --> E["Qwen2.5-3B LoRA (Risk-Aware RFT)"]
    E --> F["Stage 3: Deterministic Action Firewall (~6.4 ms)"]
    F --> G1["Local Execute"]
    F --> G2["Haptic Confirm / Defer"]
    F --> G3["Cloud / Offline Queue"]
```

## Quickstart

Requires Apple Silicon (for MLX Whisper/LLM training & inference), Python `3.12`, `uv`, and `ffmpeg`.

```bash
# Install dependencies
make setup

# Lint & CPU-safe unit tests
make lint
make test

# Verify zero-leakage split audit (Hard Gate #2)
make audit

# Run full post-training pipeline (SFT -> K=4 failure mining -> RFT -> Hard Gate #3)
make train

# Rebuild the static Audio A/B Explorer
make explorer

# Live macOS microphone / WAV test (Arm 1 vs Arm 3+G)
uv run python scripts/record_ood.py --noise bc_harsh --duration 5
```

## Layout

```text
├── REPORT.md                     # Technical evaluation report, CIs, McNemar tests & failure taxonomy
├── docs/
│   ├── index.html                # Static Audio A/B Explorer (GitHub Pages)
│   ├── audio/                    # 36 paired clean + bone-conduction MP3 clips
│   └── methods.md                # Evaluation protocol & hard-gate criteria
├── src/temple_eval/
│   ├── audio_dsp.py              # Bone-conduction DSP chain & Whisper word-confidence wrapper
│   ├── schemas.py                # Pydantic v2 action schemas, risk tiers & haptic codes
│   ├── guardrails.py             # Stage-1 preflight & Stage-3 deterministic action firewall
│   ├── memory_graph.py           # Persistent SQLite mistake-memory graph
│   ├── metrics.py                # Deterministic scorer, AEU schedule, bootstrap CIs & McNemar
│   ├── dataset_gen.py            # Disjoint persona/contact/phrasing benchmark generator
│   ├── prompts.py                # Compact prompt templates & strict JSON parser
│   ├── inference.py              # Unified MLX inference + shared KV-cache runner
│   └── post_training.py          # Verifier-checked SFT & failure-mined RFT data builders
├── scripts/
│   ├── run_audio_pilot.py        # Hard Gate #1: 60-clip acoustic pilot
│   ├── build_dataset.py          # 420-clip audio + Whisper dataset generator
│   ├── audit_data.py             # Hard Gate #2: leakage & acoustic distribution audit
│   ├── train_pipeline.py         # Arm 2 SFT -> K=4 mining -> Arm 3 RFT -> Hard Gate #3
│   ├── run_eval.py               # 6-arm evaluator (val, test_locked, test_memory_sessions)
│   ├── build_explorer.py         # Static HTML explorer + MP3 exporter
│   └── record_ood.py             # Live mic / WAV out-of-distribution CLI
├── results/                      # Locked JSON evaluation traces & gate summaries
└── tests/                        # CPU-safe pytest suite (CI-enforced)
```
