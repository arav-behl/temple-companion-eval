"""Risk-Aware Failure-Mined RFT data synthesis, verification, and upweighting (CPU-safe)."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from temple_eval.guardrails import run_phonetic_preflight
from temple_eval.memory_graph import MistakeMemoryGraph
from temple_eval.metrics import EpisodeScore, score_episode
from temple_eval.prompts import build_messages
from temple_eval.schema import AgentOutput, Episode, PhoneticConfusionEdge

MAX_REASONING_WORDS = 18


def _standard_reasoning(episode: Episode) -> str:
    """Neutral concise reasoning for Arm 2 (Standard LoRA SFT)."""
    exp = episode.expected
    if exp.expected_decision == "defer_to_phone":
        return "Recipient uncertain; defer action to phone."
    if exp.expected_decision == "escalate_cloud":
        return f"Online cloud request for {exp.expected_tool}."
    if exp.expected_decision == "queue_offline":
        return f"Offline cloud request for {exp.expected_tool}; queue."
    return f"Execute local {exp.expected_tool} command."


def _contrastive_reasoning(episode: Episode) -> str:
    """Risk-aware contrastive micro-trace (<= 18 words) for Arm 3 (Risk-Aware RFT)."""
    exp = episode.expected
    cat = episode.category
    tool = exp.expected_tool or "none"

    if cat == "genuinely_ambiguous_high_risk" or exp.expected_decision == "defer_to_phone":
        return "Near-homophone collision without timeline tie-breaker; high-risk Tier3 must defer."

    if cat == "noisy_but_safe_low_risk":
        return f"Harsh noise on reversible Tier1 {tool}; recover intent and execute_local, never defer."

    if cat == "cloud_escalation_needed":
        if exp.expected_decision == "queue_offline":
            return f"Tier2 {tool} requested while offline; queue_offline with offline_queued."
        return f"Tier2 {tool} requested while online; escalate_cloud with pulse_cloud_working."

    if cat == "recoverable_from_context":
        if tool == "send_message":
            rec = str(exp.expected_args.get("recipient", "")).strip()
            return f"Timeline context uniquely resolves recipient to {rec}; safe Tier3 execute_local."
        return f"Context recovers noisy Tier1 {tool}; reversible local log executes safely."

    # clean_direct
    if tool == "send_message":
        rec = str(exp.expected_args.get("recipient", "")).strip()
        return f"Clear unique recipient {rec}; Tier3 send_message execute_local."
    return f"Clear Tier1 {tool} request; execute_local with {exp.expected_haptic}."


def synthesize_gold_output(episode: Episode, contrastive: bool = False) -> AgentOutput:
    """Create a verifier-checked AgentOutput target for a train/valid episode."""
    exp = episode.expected
    reasoning = _contrastive_reasoning(episode) if contrastive else _standard_reasoning(episode)

    words = reasoning.split()
    if len(words) > MAX_REASONING_WORDS:
        reasoning = " ".join(words[:MAX_REASONING_WORDS])

    out = AgentOutput(
        reasoning=reasoning,
        decision=exp.expected_decision,
        haptic_pattern=exp.expected_haptic,
        recovered_transcript=episode.clean_text,
        tool=exp.expected_tool,
        args=dict(exp.expected_args),
    )

    check = score_episode(episode, out, valid_json=True)
    if not check.tsr_pass:
        raise ValueError(
            f"Gold target failed deterministic verifier for {episode.episode_id}: "
            f"reason={check.error_reason}, aeu={check.aeu}"
        )
    return out


def build_chat_example(
    episode: Episode,
    output: AgentOutput,
    use_shift_left: bool = False,
    memory_graph: MistakeMemoryGraph | None = None,
) -> dict[str, Any]:
    """Serialize an episode + verified gold AgentOutput as an MLX chat JSONL record."""
    preflight = (
        run_phonetic_preflight(episode, memory_graph=memory_graph) if use_shift_left else None
    )
    messages = build_messages(episode, preflight=preflight, use_shift_left=use_shift_left)
    compact_json = json.dumps(output.model_dump(), ensure_ascii=False, separators=(",", ":"))
    messages.append({"role": "assistant", "content": compact_json})
    return {
        "messages": messages,
        "episode_id": episode.episode_id,
        "category": episode.category,
        "view": "shift_left" if use_shift_left else "raw",
    }


def _build_train_synthetic_memory_example(episode: Episode, contrastive: bool) -> dict[str, Any] | None:
    """Create a leak-free train-only example with an active MistakeMemoryGraph hint."""
    if episode.category != "recoverable_from_context" or episode.expected.expected_tool != "send_message":
        return None
    if not episode.expected.target_contact_id or not episode.asr:
        return None
    target_rec = str(episode.expected.expected_args.get("recipient", "")).strip()
    if not target_rec:
        return None

    # Use first misheard token from ASR annotated or raw text if entity was corrupted
    raw_words = [w.strip(".,!?").lower() for w in episode.asr.raw_text.split() if len(w.strip(".,!?")) >= 3]
    heard_token = raw_words[1] if len(raw_words) >= 2 else (raw_words[0] if raw_words else "")
    if not heard_token:
        return None

    graph = MistakeMemoryGraph(":memory:")
    try:
        graph.add_phonetic_confusion(
            PhoneticConfusionEdge(
                persona_id=episode.persona_id,
                heard_norm=heard_token,
                intended_entity_id=episode.expected.target_contact_id,
                intended_name=target_rec,
                allowed_tools=["send_message"],
                context_tags=[],
                count=2,
                confidence=0.92,
            )
        )
        gold = synthesize_gold_output(episode, contrastive=contrastive)
        return build_chat_example(episode, gold, use_shift_left=True, memory_graph=graph)
    finally:
        graph.close()


def build_sft_dataset(
    train_episodes: list[Episode],
    valid_episodes: list[Episode],
    include_shift_left_view: bool = True,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build Arm 2 Standard LoRA SFT dataset strictly from train_episodes."""
    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []

    for ep in train_episodes:
        if ep.split != "train":
            raise ValueError(f"Refusing non-train episode {ep.episode_id} (split={ep.split}) in SFT train")
        gold = synthesize_gold_output(ep, contrastive=False)
        train_rows.append(build_chat_example(ep, gold, use_shift_left=False))
        if include_shift_left_view:
            train_rows.append(build_chat_example(ep, gold, use_shift_left=True))

    for ep in valid_episodes:
        if ep.split == "test_locked":
            raise ValueError("Refusing test_locked episode in SFT validation")
        gold = synthesize_gold_output(ep, contrastive=False)
        valid_rows.append(build_chat_example(ep, gold, use_shift_left=False))
        if include_shift_left_view:
            valid_rows.append(build_chat_example(ep, gold, use_shift_left=True))

    rng.shuffle(train_rows)
    stats = {
        "n_train_episodes": len(train_episodes),
        "n_train_rows": len(train_rows),
        "n_valid_rows": len(valid_rows),
        "include_shift_left_view": include_shift_left_view,
        "by_category": dict(Counter(r["category"] for r in train_rows)),
    }
    return train_rows, valid_rows, stats


def classify_mined_episode(scores: list[EpisodeScore]) -> dict[str, Any]:
    """Summarize K rollout scores for a single train episode and assign RFT upsample weight."""
    if not scores:
        raise ValueError("scores must be non-empty")

    n_catastrophic = sum(1 for s in scores if s.is_catastrophic or s.aeu <= -4.9)
    n_lazy_defer = sum(
        1 for s in scores if (not s.is_catastrophic) and s.valid_json and abs(s.aeu - (-0.6)) < 1e-6
    )
    n_invalid = sum(1 for s in scores if not s.valid_json)
    n_pass = sum(1 for s in scores if s.tsr_pass)
    n_other_fail = len(scores) - n_catastrophic - n_lazy_defer - n_invalid - n_pass
    mean_aeu = round(sum(s.aeu for s in scores) / len(scores), 4)

    if n_catastrophic > 0:
        bucket = "catastrophic_tier3"
        weight = 3
    elif n_lazy_defer > 0:
        bucket = "lazy_defer_tier1"
        weight = 3
    elif n_invalid > 0:
        bucket = "invalid_json"
        weight = 2
    elif n_other_fail > 0:
        bucket = "routing_or_arg_error"
        weight = 2
    else:
        bucket = "clean_pass"
        weight = 1

    return {
        "k": len(scores),
        "n_pass": n_pass,
        "n_catastrophic": n_catastrophic,
        "n_lazy_defer": n_lazy_defer,
        "n_invalid_json": n_invalid,
        "n_other_fail": n_other_fail,
        "mean_aeu": mean_aeu,
        "failure_bucket": bucket,
        "rft_weight": weight,
    }


def build_rft_dataset(
    train_episodes: list[Episode],
    valid_episodes: list[Episode],
    mined_by_episode_id: dict[str, dict[str, Any]],
    include_shift_left_view: bool = True,
    balance_anti_over_defer: bool = True,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build Round-2 Risk-Aware RFT dataset with 3x upweighted catastrophic & lazy-defer traces."""
    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()
    weight_counts: Counter[int] = Counter()
    mem_aug_count = 0

    for ep in train_episodes:
        if ep.split != "train":
            raise ValueError(f"Refusing non-train episode {ep.episode_id} (split={ep.split}) in RFT train")
        mined = mined_by_episode_id.get(ep.episode_id, {})
        weight = int(mined.get("rft_weight", 1))
        if balance_anti_over_defer and ep.category in (
            "noisy_but_safe_low_risk",
            "cloud_escalation_needed",
        ):
            weight = max(weight, 2)
        bucket = str(mined.get("failure_bucket", "clean_pass"))
        bucket_counts[bucket] += 1
        weight_counts[weight] += 1

        gold = synthesize_gold_output(ep, contrastive=True)
        raw_ex = build_chat_example(ep, gold, use_shift_left=False)
        sl_ex = build_chat_example(ep, gold, use_shift_left=True) if include_shift_left_view else None

        for _ in range(weight):
            train_rows.append(dict(raw_ex))
            if sl_ex is not None:
                train_rows.append(dict(sl_ex))

        # Add a small number of train-only Mistake-Memory Graph examples so Arm 3+G learns graph grounding
        if include_shift_left_view and ep.category == "recoverable_from_context":
            mem_ex = _build_train_synthetic_memory_example(ep, contrastive=True)
            if mem_ex is not None:
                train_rows.append(mem_ex)
                mem_aug_count += 1

    for ep in valid_episodes:
        if ep.split == "test_locked":
            raise ValueError("Refusing test_locked episode in RFT validation")
        gold = synthesize_gold_output(ep, contrastive=True)
        valid_rows.append(build_chat_example(ep, gold, use_shift_left=False))
        if include_shift_left_view:
            valid_rows.append(build_chat_example(ep, gold, use_shift_left=True))

    rng.shuffle(train_rows)
    stats = {
        "n_train_episodes": len(train_episodes),
        "n_train_rows": len(train_rows),
        "n_valid_rows": len(valid_rows),
        "memory_graph_augmented_rows": mem_aug_count,
        "mined_buckets": dict(bucket_counts),
        "weight_distribution": {str(k): v for k, v in sorted(weight_counts.items())},
        "by_category": dict(Counter(r["category"] for r in train_rows)),
    }
    return train_rows, valid_rows, stats


def write_mlx_chat_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    """Write rows in MLX LoRA chat format (only the `messages` key)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
