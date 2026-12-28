"""Hard Gate #2 audit: strict zero-leakage, phrasing-family disjointness, counts & entity corruption."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from temple_eval.dataset import load_episodes_jsonl
from temple_eval.schema import Episode

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _extract_sets(episodes: list[Episode]) -> dict[str, set[str]]:
    return {
        "personas": {e.persona_id for e in episodes},
        "phrasings": {e.phrasing_family for e in episodes},
        "full_names": {c.name.lower() for e in episodes for c in e.contacts},
        "first_names": {c.name.split()[0].lower() for e in episodes for c in e.contacts},
        "timelines": {tl.text.lower() for e in episodes for tl in e.life_timeline},
        "clean_texts": {e.clean_text.lower() for e in episodes},
    }


def _split_stats(episodes: list[Episode]) -> dict:
    by_cat = Counter(e.category for e in episodes)
    by_tier = Counter(e.noise_tier for e in episodes)
    by_net = Counter(e.current_state.network for e in episodes)

    tier_wer = {}
    for tier in ("clean", "bc_mild", "bc_harsh"):
        subset = [e for e in episodes if e.noise_tier == tier and e.asr and e.asr.wer is not None]
        if subset:
            tier_wer[tier] = round(sum(e.asr.wer for e in subset) / len(subset), 4)

    rec = [e for e in episodes if e.category == "recoverable_from_context" and e.asr is not None]
    rec_corrupt_rate = (
        round(sum(1 for e in rec if e.asr.entity_corrupted) / len(rec), 4) if rec else 0.0
    )

    latencies = [e.asr.asr_latency_ms for e in episodes if e.asr is not None]
    mean_asr_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    return {
        "n": len(episodes),
        "categories": dict(by_cat),
        "noise_tiers": dict(by_tier),
        "network": dict(by_net),
        "mean_wer_by_tier": tier_wer,
        "recoverable_n": len(rec),
        "recoverable_entity_corrupt_rate": rec_corrupt_rate,
        "mean_asr_latency_ms": mean_asr_ms,
    }


def main() -> None:
    splits = {
        "train": load_episodes_jsonl(DATA_DIR / "train.jsonl"),
        "val": load_episodes_jsonl(DATA_DIR / "val.jsonl"),
        "test_locked": load_episodes_jsonl(DATA_DIR / "test_locked.jsonl"),
        "test_memory_sessions": load_episodes_jsonl(DATA_DIR / "test_memory_sessions.jsonl"),
    }

    sets = {name: _extract_sets(eps) for name, eps in splits.items()}
    leakage_findings: list[str] = []
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            for field in ("personas", "phrasings", "full_names", "first_names", "timelines", "clean_texts"):
                overlap = sets[a][field] & sets[b][field]
                if overlap:
                    leakage_findings.append(f"{a}<->{b} {field}: {sorted(overlap)[:5]}")

    stats = {name: _split_stats(eps) for name, eps in splits.items()}

    # Memory session specific counts & S1 corruption check
    mem = splits["test_memory_sessions"]
    s1 = [e for e in mem if e.memory_role == "session1_cold"]
    s2a = [e for e in mem if e.memory_role == "session2a_repeat"]
    s2b = [e for e in mem if e.memory_role == "session2b_counterexample"]
    s1_corrupt = round(sum(1 for e in s1 if e.asr and e.asr.entity_corrupted) / max(1, len(s1)), 4)
    s2a_corrupt = round(sum(1 for e in s2a if e.asr and e.asr.entity_corrupted) / max(1, len(s2a)), 4)

    checks = {
        "zero_leakage_all_splits": len(leakage_findings) == 0,
        "train_count_210": len(splits["train"]) == 210,
        "val_count_50": len(splits["val"]) == 50,
        "test_locked_count_100": len(splits["test_locked"]) == 100,
        "memory_sessions_20_20_20": len(s1) == 20 and len(s2a) == 20 and len(s2b) == 20,
        "all_clips_have_asr": all(e.asr is not None for eps in splits.values() for e in eps),
        "train_recoverable_corrupt_ge_50pct": stats["train"]["recoverable_entity_corrupt_rate"] >= 0.50,
        "val_recoverable_corrupt_ge_50pct": stats["val"]["recoverable_entity_corrupt_rate"] >= 0.50,
    }
    passed = all(checks.values())

    report = {
        "hard_gate_2_passed": passed,
        "checks": checks,
        "leakage_findings": leakage_findings,
        "split_stats": stats,
        "memory_session_stats": {
            "n_s1": len(s1),
            "n_s2a": len(s2a),
            "n_s2b": len(s2b),
            "s1_entity_corrupt_rate": s1_corrupt,
            "s2a_entity_corrupt_rate": s2a_corrupt,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "data_audit.json").write_text(json.dumps(report, indent=2))

    print("\n=== HARD GATE #2 DATA AUDIT ===")
    for name, st in stats.items():
        print(
            f"  {name:22s} | n={st['n']:3d} | WER={st['mean_wer_by_tier']} | "
            f"Recov Corrupt={st['recoverable_entity_corrupt_rate']*100:5.1f}% (n={st['recoverable_n']}) | "
            f"ASR={st['mean_asr_latency_ms']:.1f}ms"
        )
    print(
        f"  Memory Sessions: S1={len(s1)} (corrupt={s1_corrupt*100:.1f}%), "
        f"S2a={len(s2a)} (corrupt={s2a_corrupt*100:.1f}%), S2b={len(s2b)}"
    )
    print(f"  Leakage findings: {leakage_findings}")
    print(f"  Checks: {checks}")
    print(f"  HARD GATE #2 PASSED: {passed}")

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
