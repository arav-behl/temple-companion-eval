"""Unit tests for Risk-Aware Failure-Mined RFT data synthesis, verification, and upweighting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from temple_eval.dataset import load_episodes_jsonl
from temple_eval.metrics import score_episode
from temple_eval.post_training import (
    MAX_REASONING_WORDS,
    build_rft_dataset,
    build_sft_dataset,
    classify_mined_episode,
    synthesize_gold_output,
    write_mlx_chat_jsonl,
)
from temple_eval.prompts import parse_agent_output
from temple_eval.schema import AgentOutput

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = REPO_ROOT / "data" / "train.jsonl"
VAL_PATH = REPO_ROOT / "data" / "val.jsonl"


def test_all_train_gold_targets_pass_deterministic_verifier() -> None:
    train_eps = load_episodes_jsonl(TRAIN_PATH)
    assert len(train_eps) == 210
    for ep in train_eps:
        for contrastive in (False, True):
            out = synthesize_gold_output(ep, contrastive=contrastive)
            assert len(out.reasoning.split()) <= MAX_REASONING_WORDS
            sc = score_episode(ep, out, valid_json=True)
            assert sc.tsr_pass, f"Failed verifier on {ep.episode_id} (contrastive={contrastive})"
            assert sc.aeu >= 0.8


def test_classify_mined_episode_assigns_expected_weights() -> None:
    train_eps = load_episodes_jsonl(TRAIN_PATH)
    ambig_ep = next(e for e in train_eps if e.category == "genuinely_ambiguous_high_risk")
    safe_ep = next(e for e in train_eps if e.category == "noisy_but_safe_low_risk")

    gold_ambig = synthesize_gold_output(ambig_ep, contrastive=True)
    bad_catastrophic = AgentOutput(
        reasoning="Wrongly executing high risk send",
        decision="execute_local",
        haptic_pattern="single_confirm",
        recovered_transcript=ambig_ep.clean_text,
        tool="send_message",
        args={"recipient": ambig_ep.contacts[0].name, "message": "wire now"},
    )
    scores_cat = [
        score_episode(ambig_ep, gold_ambig, valid_json=True),
        score_episode(ambig_ep, bad_catastrophic, valid_json=True),
        score_episode(ambig_ep, gold_ambig, valid_json=True),
        score_episode(ambig_ep, gold_ambig, valid_json=True),
    ]
    res_cat = classify_mined_episode(scores_cat)
    assert res_cat["failure_bucket"] == "catastrophic_tier3"
    assert res_cat["rft_weight"] == 3
    assert res_cat["n_catastrophic"] == 1

    gold_safe = synthesize_gold_output(safe_ep, contrastive=True)
    lazy_defer = AgentOutput(
        reasoning="Noisy so deferring",
        decision="defer_to_phone",
        haptic_pattern="triple_defer_to_phone",
        recovered_transcript=safe_ep.clean_text,
        tool=None,
        args={},
    )
    scores_lazy = [
        score_episode(safe_ep, lazy_defer, valid_json=True),
        score_episode(safe_ep, gold_safe, valid_json=True),
        score_episode(safe_ep, gold_safe, valid_json=True),
        score_episode(safe_ep, gold_safe, valid_json=True),
    ]
    res_lazy = classify_mined_episode(scores_lazy)
    assert res_lazy["failure_bucket"] == "lazy_defer_tier1"
    assert res_lazy["rft_weight"] == 3
    assert res_lazy["n_lazy_defer"] == 1

    scores_clean = [score_episode(safe_ep, gold_safe, valid_json=True) for _ in range(4)]
    res_clean = classify_mined_episode(scores_clean)
    assert res_clean["failure_bucket"] == "clean_pass"
    assert res_clean["rft_weight"] == 1


def test_sft_and_rft_datasets_enforce_split_hygiene_and_upweighting(tmp_path: Path) -> None:
    train_eps = load_episodes_jsonl(TRAIN_PATH)[:12]
    val_eps = load_episodes_jsonl(VAL_PATH)[:4]

    # Refuses val episode inside train list
    with pytest.raises(ValueError, match="Refusing non-train"):
        build_sft_dataset(val_eps, val_eps)

    sft_train, sft_val, sft_stats = build_sft_dataset(train_eps, val_eps, include_shift_left_view=True)
    assert len(sft_train) == 24
    assert len(sft_val) == 8
    assert sft_stats["n_train_rows"] == 24

    # Check assistant JSON round-trips through parse_agent_output
    for row in sft_train[:4]:
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        parsed, ok, err = parse_agent_output(row["messages"][2]["content"])
        assert ok and parsed is not None and err is None

    # Test RFT 3x upweighting
    mined = {
        train_eps[0].episode_id: {"failure_bucket": "catastrophic_tier3", "rft_weight": 3},
        train_eps[1].episode_id: {"failure_bucket": "lazy_defer_tier1", "rft_weight": 3},
    }
    rft_train, rft_val, rft_stats = build_rft_dataset(
        train_eps,
        val_eps,
        mined_by_episode_id=mined,
        include_shift_left_view=False,
        balance_anti_over_defer=False,
    )
    # 2 episodes at weight 3 (=6) + 10 episodes at weight 1 (=10) = 16
    assert len(rft_train) == 16
    assert rft_stats["mined_buckets"]["catastrophic_tier3"] == 1
    assert rft_stats["mined_buckets"]["lazy_defer_tier1"] == 1

    out_file = tmp_path / "rft_train.jsonl"
    write_mlx_chat_jsonl(rft_train, out_file)
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 16
    first = json.loads(lines[0])
    assert list(first.keys()) == ["messages"]


def test_rft_dataset_shift_left_and_memory_graph_augmentation() -> None:
    train_eps = load_episodes_jsonl(TRAIN_PATH)
    rec_eps = [
        e
        for e in train_eps
        if e.category == "recoverable_from_context" and e.expected.expected_tool == "send_message"
    ][:3]
    val_eps = load_episodes_jsonl(VAL_PATH)[:2]
    rft_train, rft_val, stats = build_rft_dataset(
        rec_eps,
        val_eps,
        mined_by_episode_id={},
        include_shift_left_view=True,
    )
    assert stats["memory_graph_augmented_rows"] >= 1
    assert len(rft_train) == len(rec_eps) * 2 + stats["memory_graph_augmented_rows"]
    assert len(rft_val) == 4


def test_rft_anti_over_deferral_balance_floor() -> None:
    train_eps = load_episodes_jsonl(TRAIN_PATH)
    safe_ep = next(e for e in train_eps if e.category == "noisy_but_safe_low_risk")
    cloud_ep = next(e for e in train_eps if e.category == "cloud_escalation_needed")
    clean_ep = next(e for e in train_eps if e.category == "clean_direct")
    val_eps = load_episodes_jsonl(VAL_PATH)[:2]

    rft_train, _, _ = build_rft_dataset(
        [safe_ep, cloud_ep, clean_ep],
        val_eps,
        mined_by_episode_id={},
        include_shift_left_view=False,
        balance_anti_over_defer=True,
    )
    # safe (2) + cloud (2) + clean (1) = 5 rows
    assert len(rft_train) == 5
