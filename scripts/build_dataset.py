"""Checkpoint 2: Build 360 core + 60 memory-session episodes with real TTS, locked BC DSP & mlx-whisper."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from temple_eval.audio import (
    DEFAULT_DSP_CONFIG,
    apply_bone_conduction_dsp,
    synthesize_tts,
    transcribe_whisper,
)
from temple_eval.dataset import (
    generate_core_split,
    generate_memory_session_episodes,
    save_episodes_jsonl,
)
from temple_eval.memory_graph import normalize_token, phonetic_match_score
from temple_eval.schema import ASRCache, ASRWord, Episode

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CLEAN_AUDIO_DIR = DATA_DIR / "audio" / "clean"
DEGRADED_AUDIO_DIR = DATA_DIR / "audio" / "degraded"

VERB_SKIP = {
    "message", "messages", "text", "texts", "tell", "send", "ping", "buzz", "let",
    "please", "hey", "next", "then", "take", "lets", "to", "a", "the", "that", "about",
    "for", "me", "my", "i", "is", "are", "and", "of", "on", "in", "at", "method", "methods",
}


def _extract_session1_heard_norm(ep: Episode) -> str:
    """Extract the real misheard token from Session 1 Whisper output for simulated 1-tap correction."""
    edge = ep.correction_edge or {}
    fallback = str(edge.get("fallback_heard_norm", "")).strip().lower()
    if ep.asr is None or not ep.asr.raw_text.strip():
        return fallback

    target_first = normalize_token(str(edge.get("intended_name", "")).split()[0])
    words = normalize_token(ep.asr.raw_text).split()
    head = words[:5]

    # Prefer tokens in head (positions 0..4) that aren't stop/verb words and differ from exact target name
    candidates = [w for w in head if len(w) >= 3 and w not in VERB_SKIP]
    # Also check low-confidence words in positions 0..4
    low_conf = [
        normalize_token(w.word)
        for w in ep.asr.words[:5]
        if w.prob < 0.65 and len(normalize_token(w.word)) >= 3 and normalize_token(w.word) not in VERB_SKIP
    ]
    pool = low_conf or candidates
    if not pool:
        return fallback

    # Pick token with highest phonetic affinity to target_first (or first non-verb slot after "message")
    scored = sorted(pool, key=lambda tok: phonetic_match_score(tok, target_first), reverse=True)
    chosen = scored[0]
    if chosen == target_first and len(scored) > 1:
        chosen = scored[1]
    return chosen or fallback


def _process_episodes(episodes: list[Episode], label: str) -> list[Episode]:
    t0 = time.perf_counter()
    print(f"\n[Build:{label}] Synthesizing {len(episodes)} clean TTS clips...")

    def _synth(ep: Episode) -> tuple[str, Path]:
        out_wav = CLEAN_AUDIO_DIR / f"{ep.episode_id}_clean.wav"
        synthesize_tts(ep.clean_text, out_wav, voice=ep.voice)
        return ep.episode_id, out_wav

    with ThreadPoolExecutor(max_workers=4) as ex:
        clean_map = dict(ex.map(_synth, episodes))

    print(f"[Build:{label}] Applying locked bone-conduction + BLE-Opus DSP...")

    def _dsp(ep: Episode) -> tuple[str, Path]:
        out_wav = DEGRADED_AUDIO_DIR / f"{ep.episode_id}_{ep.noise_tier}.wav"
        if not out_wav.exists() or out_wav.stat().st_size < 1000:
            apply_bone_conduction_dsp(
                clean_map[ep.episode_id],
                out_wav,
                tier=ep.noise_tier,
                seed=ep.episode_id,
                config=DEFAULT_DSP_CONFIG,
            )
        return ep.episode_id, out_wav

    with ThreadPoolExecutor(max_workers=6) as ex:
        deg_map = dict(ex.map(_dsp, episodes))

    print(f"[Build:{label}] Transcribing {len(episodes)} clips with mlx-whisper (base.en)...")
    for idx, ep in enumerate(episodes, start=1):
        c_wav = clean_map[ep.episode_id]
        d_wav = deg_map[ep.episode_id]
        asr_dict = transcribe_whisper(
            d_wav,
            reference_text=ep.clean_text,
            target_entity=ep.expected.target_entity,
        )
        ep.clean_wav = str(c_wav.relative_to(ROOT))
        ep.degraded_wav = str(d_wav.relative_to(ROOT))
        ep.asr = ASRCache(
            raw_text=asr_dict["raw_text"],
            words=[ASRWord(**w) for w in asr_dict["words"]],
            annotated_text=asr_dict["annotated_text"],
            compression_ratio=asr_dict["compression_ratio"],
            asr_latency_ms=asr_dict["asr_latency_ms"],
            wer=asr_dict["wer"],
            entity_corrupted=asr_dict["entity_corrupted"],
        )
        if idx % 50 == 0 or idx == len(episodes):
            print(f"  [{label}] {idx}/{len(episodes)} transcribed ({time.perf_counter() - t0:.1f}s)")

    return episodes


def main() -> None:
    t_start = time.perf_counter()
    CLEAN_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    DEGRADED_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    train_eps = generate_core_split("train")
    val_eps = generate_core_split("val")
    test_eps = generate_core_split("test_locked")
    mem_eps = generate_memory_session_episodes()

    # Warm up mlx-whisper on 1 clip before timing dataset ASR
    warm_wav = CLEAN_AUDIO_DIR / f"{train_eps[0].episode_id}_clean.wav"
    synthesize_tts(train_eps[0].clean_text, warm_wav, voice=train_eps[0].voice)
    _ = transcribe_whisper(warm_wav)

    train_eps = _process_episodes(train_eps, "train")
    save_episodes_jsonl(train_eps, DATA_DIR / "train.jsonl")

    val_eps = _process_episodes(val_eps, "val")
    save_episodes_jsonl(val_eps, DATA_DIR / "val.jsonl")

    test_eps = _process_episodes(test_eps, "test_locked")
    save_episodes_jsonl(test_eps, DATA_DIR / "test_locked.jsonl")

    mem_eps = _process_episodes(mem_eps, "test_memory_sessions")

    # Populate real post-Session-1 1-tap correction edges from actual Whisper outputs
    s1_by_pair: dict[str, Episode] = {
        ep.memory_pair_id: ep for ep in mem_eps if ep.memory_role == "session1_cold" and ep.memory_pair_id
    }
    for pair_id, s1_ep in s1_by_pair.items():
        heard_norm = _extract_session1_heard_norm(s1_ep)
        for ep in mem_eps:
            if ep.memory_pair_id == pair_id and ep.correction_edge is not None:
                ep.correction_edge["heard_norm"] = heard_norm

    save_episodes_jsonl(mem_eps, DATA_DIR / "test_memory_sessions.jsonl")

    print(
        f"\n[Build] Complete in {time.perf_counter() - t_start:.1f}s: "
        f"train={len(train_eps)}, val={len(val_eps)}, test_locked={len(test_eps)}, "
        f"test_memory_sessions={len(mem_eps)}"
    )


if __name__ == "__main__":
    main()
