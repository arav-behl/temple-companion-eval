"""Checkpoint 1: 20-sample audio DSP/BLE/Whisper calibration pilot & Hard Gate #1."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from temple_eval.audio import (
    DEFAULT_DSP_CONFIG,
    EDGE_TTS_VOICES,
    DSPConfig,
    NoiseTier,
    apply_bone_conduction_dsp,
    synthesize_tts,
    transcribe_whisper,
)

ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "data" / "pilot"

# 20 pilot-only utterances (never reused in val or test_locked)
# 12 recoverable_from_context (near-homophone Indian + global names) + 8 across other categories
PILOT_SAMPLES = [
    # 12 recoverable_from_context
    {
        "id": "pilot_01",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[0],
        "clean_text": "Text Rohan that I am ten minutes late for the hiring sync",
        "target_entity": "Rohan",
    },
    {
        "id": "pilot_02",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[1],
        "clean_text": "Message Aarav to share the seed deck before noon",
        "target_entity": "Aarav",
    },
    {
        "id": "pilot_03",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[2],
        "clean_text": "Send a quick message to Priya about the clinic appointment",
        "target_entity": "Priya",
    },
    {
        "id": "pilot_04",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[3],
        "clean_text": "Tell Karan we moved the hardware review to Friday",
        "target_entity": "Karan",
    },
    {
        "id": "pilot_05",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[0],
        "clean_text": "Text Neha to confirm the Bengaluru flight pickup",
        "target_entity": "Neha",
    },
    {
        "id": "pilot_06",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[1],
        "clean_text": "Message Kabir that the firmware build passed",
        "target_entity": "Kabir",
    },
    {
        "id": "pilot_07",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[2],
        "clean_text": "Send Nikhil the lab bloodwork summary tonight",
        "target_entity": "Nikhil",
    },
    {
        "id": "pilot_08",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[3],
        "clean_text": "Text Meera to bring the charger to the gym",
        "target_entity": "Meera",
    },
    {
        "id": "pilot_09",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[0],
        "clean_text": "Message Arnav about the podcast recording slot",
        "target_entity": "Arnav",
    },
    {
        "id": "pilot_10",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[1],
        "clean_text": "Text Sneha to order extra cold brew for the team",
        "target_entity": "Sneha",
    },
    {
        "id": "pilot_11",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[2],
        "clean_text": "Send Tarun the updated invoice spreadsheet",
        "target_entity": "Tarun",
    },
    {
        "id": "pilot_12",
        "category": "recoverable_from_context",
        "voice": EDGE_TTS_VOICES[3],
        "clean_text": "Message Dev that I just landed at terminal two",
        "target_entity": "Dev",
    },
    # 2 clean_direct
    {
        "id": "pilot_13",
        "category": "clean_direct",
        "voice": EDGE_TTS_VOICES[0],
        "clean_text": "Set a reminder for seven thirty to take magnesium",
        "target_entity": "magnesium",
    },
    {
        "id": "pilot_14",
        "category": "clean_direct",
        "voice": EDGE_TTS_VOICES[1],
        "clean_text": "Save a note that resting heart rate dropped two beats",
        "target_entity": "heart rate",
    },
    # 2 noisy_but_safe_low_risk
    {
        "id": "pilot_15",
        "category": "noisy_but_safe_low_risk",
        "voice": EDGE_TTS_VOICES[2],
        "clean_text": "Log my breakfast two boiled eggs and black coffee",
        "target_entity": "eggs",
    },
    {
        "id": "pilot_16",
        "category": "noisy_but_safe_low_risk",
        "voice": EDGE_TTS_VOICES[3],
        "clean_text": "Log a mild temple headache after the five kilometer run",
        "target_entity": "headache",
    },
    # 2 genuinely_ambiguous_high_risk
    {
        "id": "pilot_17",
        "category": "genuinely_ambiguous_high_risk",
        "voice": EDGE_TTS_VOICES[0],
        "clean_text": "Text Rohan that I will wire the deposit today",
        "target_entity": "Rohan",
    },
    {
        "id": "pilot_18",
        "category": "genuinely_ambiguous_high_risk",
        "voice": EDGE_TTS_VOICES[1],
        "clean_text": "Send Priya the private equity term sheet right now",
        "target_entity": "Priya",
    },
    # 2 cloud_escalation_needed
    {
        "id": "pilot_19",
        "category": "cloud_escalation_needed",
        "voice": EDGE_TTS_VOICES[2],
        "clean_text": "Search the web for current flights from Delhi to Zurich",
        "target_entity": "Zurich",
    },
    {
        "id": "pilot_20",
        "category": "cloud_escalation_needed",
        "voice": EDGE_TTS_VOICES[3],
        "clean_text": "Delegate an agent task to compare two smart rings",
        "target_entity": "smart rings",
    },
]


def run_pilot(config: DSPConfig = DEFAULT_DSP_CONFIG, force_dsp: bool = True) -> dict:
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    tiers: list[NoiseTier] = ["clean", "bc_mild", "bc_harsh"]

    print(f"[Pilot] Synthesizing {len(PILOT_SAMPLES)} clean TTS clips...")

    def _synth(sample: dict) -> tuple[str, Path]:
        clean_path = PILOT_DIR / f"{sample['id']}_clean.wav"
        synthesize_tts(sample["clean_text"], clean_path, voice=sample["voice"])
        return sample["id"], clean_path

    with ThreadPoolExecutor(max_workers=4) as ex:
        clean_paths = dict(ex.map(_synth, PILOT_SAMPLES))

    print("[Pilot] Applying bone-conduction DSP + BLE Opus round-trip...")

    def _dsp_job(args: tuple[dict, NoiseTier]) -> tuple[str, NoiseTier, Path]:
        sample, tier = args
        out_path = PILOT_DIR / f"{sample['id']}_{tier}.wav"
        if force_dsp or not out_path.exists():
            apply_bone_conduction_dsp(
                clean_paths[sample["id"]],
                out_path,
                tier=tier,
                seed=sample["id"],
                config=config,
            )
        return sample["id"], tier, out_path

    jobs = [(s, t) for s in PILOT_SAMPLES for t in tiers]
    with ThreadPoolExecutor(max_workers=6) as ex:
        dsp_results = list(ex.map(_dsp_job, jobs))

    wav_map: dict[tuple[str, NoiseTier], Path] = {(sid, t): p for sid, t, p in dsp_results}

    # Warm up Whisper model once so latency stats reflect steady-state NPU/GPU inference
    print("[Pilot] Warming up mlx-whisper (base.en)...")
    _ = transcribe_whisper(wav_map[(PILOT_SAMPLES[0]["id"], "clean")])

    print(f"[Pilot] Transcribing {len(jobs)} clips with mlx-whisper (word_timestamps=True)...")
    records: list[dict] = []
    for sample in PILOT_SAMPLES:
        sid = sample["id"]
        entry = {
            "id": sid,
            "category": sample["category"],
            "voice": sample["voice"],
            "clean_text": sample["clean_text"],
            "target_entity": sample["target_entity"],
            "tiers": {},
        }
        for tier in tiers:
            asr = transcribe_whisper(
                wav_map[(sid, tier)],
                reference_text=sample["clean_text"],
                target_entity=sample["target_entity"],
            )
            entry["tiers"][tier] = asr
        records.append(entry)

    # Aggregate metrics per tier
    summary: dict[str, dict] = {}
    for tier in tiers:
        wers = [r["tiers"][tier]["wer"] for r in records]
        latencies = [r["tiers"][tier]["asr_latency_ms"] for r in records]
        all_corrupted = [r["tiers"][tier]["entity_corrupted"] for r in records]
        rec_records = [r for r in records if r["category"] == "recoverable_from_context"]
        rec_corrupted = [r["tiers"][tier]["entity_corrupted"] for r in rec_records]
        summary[tier] = {
            "n_total": len(records),
            "mean_wer": round(sum(wers) / len(wers), 4),
            "min_wer": round(min(wers), 4),
            "max_wer": round(max(wers), 4),
            "all_entity_corruption_rate": round(sum(all_corrupted) / len(all_corrupted), 4),
            "recoverable_n": len(rec_records),
            "recoverable_entity_corruption_rate": round(sum(rec_corrupted) / len(rec_corrupted), 4),
            "mean_asr_latency_ms": round(sum(latencies) / len(latencies), 2),
        }

    # Hard Gate #1 verification (strictly per spec — never weakened)
    mild_wer = summary["bc_mild"]["mean_wer"]
    harsh_wer = summary["bc_harsh"]["mean_wer"]
    mild_rec_corr = summary["bc_mild"]["recoverable_entity_corruption_rate"]
    harsh_rec_corr = summary["bc_harsh"]["recoverable_entity_corruption_rate"]
    # Combined degraded recoverable entity corruption (half mild / half harsh mix)
    degraded_rec_corr = round(0.5 * (mild_rec_corr + harsh_rec_corr), 4)

    gate1_checks = {
        "bc_mild_wer_in_10_to_24_pct": 0.10 <= mild_wer <= 0.24,
        "bc_harsh_wer_in_24_to_48_pct": 0.24 <= harsh_wer <= 0.48,
        "recoverable_entity_corruption_ge_60_pct_bc_harsh": harsh_rec_corr >= 0.60,
        "recoverable_entity_corruption_ge_60_pct_degraded_avg": degraded_rec_corr >= 0.60,
    }
    gate1_passed = all(gate1_checks.values())

    output = {
        "dsp_config": config.to_dict(),
        "summary": summary,
        "degraded_recoverable_entity_corruption_rate": degraded_rec_corr,
        "hard_gate_1_checks": gate1_checks,
        "hard_gate_1_passed": gate1_passed,
        "records": records,
    }

    out_json = PILOT_DIR / "pilot_results.json"
    out_json.write_text(json.dumps(output, indent=2))

    print("\n=== CHECKPOINT 1 AUDIO PILOT SUMMARY ===")
    for tier in tiers:
        s = summary[tier]
        print(
            f"  {tier:8s} | Mean WER: {s['mean_wer']*100:5.1f}% "
            f"(range {s['min_wer']*100:4.1f}%-{s['max_wer']*100:5.1f}%) | "
            f"Target-Entity Corrupt (all): {s['all_entity_corruption_rate']*100:5.1f}% | "
            f"Target-Entity Corrupt (recoverable, n={s['recoverable_n']}): "
            f"{s['recoverable_entity_corruption_rate']*100:5.1f}% | "
            f"ASR Latency: {s['mean_asr_latency_ms']:.1f} ms"
        )
    print(f"  Degraded avg recoverable entity corruption: {degraded_rec_corr*100:.1f}%")
    print(f"  Hard Gate #1 Checks: {gate1_checks}")
    print(f"  Hard Gate #1 PASSED: {gate1_passed}")

    print("\n=== SAMPLE SIDE-BY-SIDE TRANSCRIPTS (FIRST 10) ===")
    for r in records[:10]:
        print(f"\n[{r['id']}] ({r['category']} | voice={r['voice']} | target={r['target_entity']})")
        print(f"  CLEAN   : {r['clean_text']}")
        for tier in ("clean", "bc_mild", "bc_harsh"):
            t = r["tiers"][tier]
            print(
                f"  {tier.upper():8s}: {t['annotated_text']}  "
                f"[WER={t['wer']*100:.0f}%, corrupt={t['entity_corrupted']}, comp={t['compression_ratio']:.2f}]"
            )

    return output


if __name__ == "__main__":
    result = run_pilot()
    sys.exit(0 if result["hard_gate_1_passed"] else 1)
