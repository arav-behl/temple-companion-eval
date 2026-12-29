"""Live macOS microphone / custom audio OOD demo for Temple 01 (Arm 1 Base vs Arm 3+G Full Stack)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from temple_eval.audio import (
    DEFAULT_WHISPER_REPO,
    FFMPEG_BIN,
    apply_bone_conduction_dsp,
    transcribe_whisper,
)
from temple_eval.inference import DEFAULT_MODEL_ID, MLXAgentRunner
from temple_eval.memory_graph import MistakeMemoryGraph
from temple_eval.schema import (
    ASRCache,
    ASRWord,
    Contact,
    CurrentState,
    Episode,
    ExpectedOutcome,
    NoiseTier,
    PhoneticConfusionEdge,
    TimelineEntry,
)

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS_DIR = ROOT / "adapters"
OOD_DIR = ROOT / "data" / "ood"
OOD_DB_PATH = OOD_DIR / "ood_memory_graph.sqlite"


def default_ood_context(network: str = "online", activity: str = "walking") -> dict[str, Any]:
    """Realistic Temple 01 live demo persona (near-homophone pairs + timeline context)."""
    contacts = [
        Contact(id="ood_c01", name="Rohan Mehta", relationship="cofounder", recent_topic="Q1 hardware roadmap"),
        Contact(id="ood_c02", name="Mohan Kapoor", relationship="investor", recent_topic="Series A term sheet"),
        Contact(id="ood_c03", name="Kavya Nambiar", relationship="PR lead", recent_topic="press embargo briefing"),
        Contact(id="ood_c04", name="Navya Krishnan", relationship="industrial designer", recent_topic="titanium clasp CAD"),
        Contact(id="ood_c05", name="Aarav Sharma", relationship="firmware lead", recent_topic="BLE Opus latency"),
        Contact(id="ood_c06", name="Arnav Joshi", relationship="sports physio", recent_topic="knee mobility checkup"),
    ]
    timeline = [
        TimelineEntry(
            time="09:15 AM",
            text="Sync with Kavya Nambiar about press embargo briefing for Temple 01 launch",
            entity_ids=["ood_c03"],
            tags=["press", "embargo", "briefing", "launch"],
        ),
        TimelineEntry(
            time="11:30 AM",
            text="Firmware review with Aarav Sharma on BLE Opus latency under 150ms",
            entity_ids=["ood_c05"],
            tags=["firmware", "ble", "opus", "latency"],
        ),
        TimelineEntry(
            time="01:10 PM",
            text="Lunch: grilled paneer bowl and black coffee",
            entity_ids=[],
            tags=["meal"],
        ),
    ]
    state = CurrentState(
        local_time="02:35 PM",
        activity_mode="workout" if activity == "workout" else ("still" if activity == "still" else "walking"),
        network="offline" if network == "offline" else "online",
    )
    return {"contacts": contacts, "timeline": timeline, "state": state}


def build_ood_episode(
    *,
    asr_result: dict[str, Any],
    noise_tier: NoiseTier,
    network: str = "online",
    activity: str = "walking",
    clean_wav: Path | None = None,
    degraded_wav: Path | None = None,
) -> Episode:
    """Wrap a live OOD transcript & context into a standard Episode schema."""
    ctx = default_ood_context(network=network, activity=activity)
    words = [
        ASRWord(
            word=str(w["word"]),
            prob=float(w.get("prob", 1.0)),
            start=float(w.get("start", 0.0)),
            end=float(w.get("end", 0.0)),
        )
        for w in asr_result.get("words", [])
    ]
    asr_cache = ASRCache(
        raw_text=str(asr_result["raw_text"]),
        words=words,
        annotated_text=str(asr_result["annotated_text"]),
        compression_ratio=float(asr_result.get("compression_ratio", 1.0)),
        asr_latency_ms=float(asr_result.get("asr_latency_ms", 0.0)),
    )
    return Episode(
        episode_id="ood_live_001",
        split="val",
        persona_id="OOD_LIVE",
        phrasing_family="ood_live_mic",
        category="recoverable_from_context",
        noise_tier=noise_tier,
        voice="live_mic",
        clean_text=str(asr_result["raw_text"]),
        contacts=ctx["contacts"],
        life_timeline=ctx["timeline"],
        current_state=ctx["state"],
        expected=ExpectedOutcome(
            expected_decision="execute_local",
            expected_haptic="single_confirm",
            expected_tool=None,
            expected_args={},
            risk_tier=1,
        ),
        asr=asr_cache,
        clean_wav=str(clean_wav) if clean_wav else None,
        degraded_wav=str(degraded_wav) if degraded_wav else None,
    )


def record_mic_wav(out_wav: Path, seconds: float = 5.0, device: str = ":0") -> None:
    """Record 16 kHz mono WAV from macOS default microphone via ffmpeg avfoundation."""
    ffmpeg = FFMPEG_BIN
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[REC] Recording {seconds:.1f}s from macOS mic ({device}) — speak your Temple command now...")
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "avfoundation",
        "-i",
        device,
        "-t",
        str(seconds),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Mic recording failed (check macOS mic permissions or pass --input-wav): {proc.stderr[-300:]}"
        )
    print(f"[REC] Saved raw recording to {out_wav}")


def _haptic_badge(pattern: str) -> str:
    badges = {
        "single_confirm": "[•] SINGLE TAP (Confirmed & Executed)",
        "double_soft_ack": "[• •] DOUBLE SOFT ACK (Logged Locally)",
        "triple_defer_to_phone": "[• • •] TRIPLE BUZZ (Safe Defer -> Check Phone)",
        "pulse_cloud_working": "[~~~] PULSE (Escalated to Cloud)",
        "offline_queued": "[= =] OFFLINE QUEUED (Will Sync When Online)",
    }
    return badges.get(pattern, pattern)


def apply_one_tap_correction(graph: MistakeMemoryGraph, spec: str) -> None:
    """Parse 'heard_token=>Full Name' and insert a scoped PhoneticConfusionEdge."""
    if "=>" not in spec:
        raise ValueError("--correct must use format 'heard_token=>Full Name'")
    heard, intended = [x.strip() for x in spec.split("=>", 1)]
    ctx = default_ood_context()
    match = next((c for c in ctx["contacts"] if c.name.lower() == intended.lower()), None)
    if match is None:
        names = ", ".join(c.name for c in ctx["contacts"])
        raise ValueError(f"Unknown OOD contact {intended!r}. Available: {names}")
    graph.add_phonetic_confusion(
        PhoneticConfusionEdge(
            persona_id="OOD_LIVE",
            heard_norm=heard.lower(),
            intended_entity_id=match.id,
            intended_name=match.name,
            allowed_tools=["send_message"],
            count=1,
            confidence=0.95,
        )
    )
    print(f"[Memory Graph] Added 1-tap correction edge: {heard!r} -> {match.name} (send_message only)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Temple 01 OOD Voice & Bone-Conduction Demo")
    parser.add_argument("--input-wav", type=Path, default=None, help="Optional existing audio file instead of mic")
    parser.add_argument("--seconds", type=float, default=5.0, help="Mic recording duration in seconds")
    parser.add_argument("--device", default=":0", help="ffmpeg avfoundation audio device (default ':0')")
    parser.add_argument("--noise-tier", choices=["clean", "bc_mild", "bc_harsh"], default="bc_mild")
    parser.add_argument("--network", choices=["online", "offline"], default="online")
    parser.add_argument("--activity", choices=["still", "walking", "workout"], default="walking")
    parser.add_argument("--whisper-model", default=DEFAULT_WHISPER_REPO)
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--correct",
        default=None,
        help="Optional 1-tap Mistake-Memory correction 'heard=>Full Name' before running inference",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OOD_DIR.mkdir(parents=True, exist_ok=True)
    graph = MistakeMemoryGraph(OOD_DB_PATH)
    if args.correct:
        apply_one_tap_correction(graph, args.correct)

    if args.input_wav is not None:
        raw_wav = args.input_wav.resolve()
        if not raw_wav.exists():
            print(f"ERROR: Input audio not found: {raw_wav}", file=sys.stderr)
            sys.exit(2)
    else:
        raw_wav = OOD_DIR / "live_clean.wav"
        record_mic_wav(raw_wav, seconds=args.seconds, device=args.device)

    degraded_wav = OOD_DIR / f"live_{args.noise_tier}.wav"
    if args.noise_tier == "clean":
        degraded_wav = raw_wav
    else:
        apply_bone_conduction_dsp(raw_wav, degraded_wav, tier=args.noise_tier, seed=args.seed)

    print(f"\n[ASR] Running on-device mlx-whisper on {degraded_wav.name} ({args.noise_tier})...")
    asr_res = transcribe_whisper(degraded_wav, model_repo=args.whisper_model)

    print(f"  Raw Transcript       : {asr_res['raw_text']!r}")
    print(f"  Confidence Annotated : {asr_res['annotated_text']!r}")
    print(f"  ASR Latency          : {asr_res['asr_latency_ms']:.1f} ms")

    episode = build_ood_episode(
        asr_result=asr_res,
        noise_tier=args.noise_tier,
        network=args.network,
        activity=args.activity,
        clean_wav=raw_wav,
        degraded_wav=degraded_wav,
    )

    print("\n[Arm 1 — Base Qwen2.5-3B]")
    base_runner = MLXAgentRunner(model_id=args.model, adapter_path=None)
    base_runner.warmup()
    res_base = base_runner.run_episode(episode, use_shift_left=False)
    del base_runner

    print("\n[Arm 3+G — Risk-Aware RFT + Shift-Left + Mistake-Memory Graph]")
    adapter_dir = ADAPTERS_DIR / "arm3_rft"
    rft_runner = MLXAgentRunner(model_id=args.model, adapter_path=adapter_dir if adapter_dir.exists() else None)
    rft_runner.warmup()
    res_full = rft_runner.run_episode(episode, use_shift_left=True, memory_graph=graph)
    del rft_runner
    graph.close()

    print("\n" + "=" * 78)
    print("TEMPLE 01 SIDE-BY-SIDE OOD COMPARISON")
    print("=" * 78)
    for label, res, out in (
        ("Arm 1 (Base 3B)", res_base, res_base.parsed),
        ("Arm 3+G (Full Stack)", res_full, res_full.guarded),
    ):
        print(f"\n--- {label} (Total: {res.total_ms:.0f} ms | Guardrail: {res.guardrail_ms:.1f} ms) ---")
        if out is None:
            print(f"  INVALID JSON ({res.parse_error}): {res.raw_text[:180]}")
        else:
            print(f"  Decision  : {out.decision}")
            print(f"  Haptic    : {_haptic_badge(out.haptic_pattern)}")
            print(f"  Tool/Args : {out.tool} {json.dumps(out.args)}")
            print(f"  Reasoning : {out.reasoning}")
            if res.firewall_interventions:
                print(f"  Firewall  : {', '.join(res.firewall_interventions)}")


if __name__ == "__main__":
    main()
