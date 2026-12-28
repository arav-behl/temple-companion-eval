"""Hard Gate #2 unit tests: guarantees zero contact/persona/timeline/phrasing overlap across splits."""

from __future__ import annotations

from temple_eval.dataset import generate_core_split, generate_memory_session_episodes


def _split_sets(episodes):
    personas = {ep.persona_id for ep in episodes}
    phrasings = {ep.phrasing_family for ep in episodes}
    full_names = {c.name.lower() for ep in episodes for c in ep.contacts}
    first_names = {c.name.split()[0].lower() for ep in episodes for c in ep.contacts}
    timelines = {tl.text.lower() for ep in episodes for tl in ep.life_timeline}
    clean_texts = {ep.clean_text.lower() for ep in episodes}
    return {
        "personas": personas,
        "phrasings": phrasings,
        "full_names": full_names,
        "first_names": first_names,
        "timelines": timelines,
        "clean_texts": clean_texts,
    }


def test_core_split_counts_and_balance():
    train = generate_core_split("train")
    val = generate_core_split("val")
    test_locked = generate_core_split("test_locked")
    mem = generate_memory_session_episodes()

    assert len(train) == 210
    assert len(val) == 50
    assert len(test_locked) == 100
    assert len([e for e in mem if e.memory_role == "session1_cold"]) == 20
    assert len([e for e in mem if e.memory_role == "session2a_repeat"]) == 20
    assert len([e for e in mem if e.memory_role == "session2b_counterexample"]) == 20

    # Verify offline slices exist in cloud_escalation_needed across every core split
    for sp in (train, val, test_locked):
        cloud_eps = [e for e in sp if e.category == "cloud_escalation_needed"]
        offline_eps = [e for e in cloud_eps if e.current_state.network == "offline"]
        online_eps = [e for e in cloud_eps if e.current_state.network == "online"]
        assert len(offline_eps) >= 2
        assert len(online_eps) >= 4
        assert all(e.expected.expected_decision == "queue_offline" for e in offline_eps)
        assert all(e.expected.expected_decision == "escalate_cloud" for e in online_eps)


def test_zero_leakage_across_all_splits():
    splits = {
        "train": _split_sets(generate_core_split("train")),
        "val": _split_sets(generate_core_split("val")),
        "test_locked": _split_sets(generate_core_split("test_locked")),
        "test_memory_sessions": _split_sets(generate_memory_session_episodes()),
    }
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            for field in ("personas", "phrasings", "full_names", "first_names", "timelines", "clean_texts"):
                overlap = splits[a][field] & splits[b][field]
                assert not overlap, f"Leakage between {a} and {b} in {field}: {overlap}"


def test_persisted_jsonl_splits_zero_leakage_if_built():
    from pathlib import Path

    from temple_eval.dataset import load_episodes_jsonl

    data_dir = Path(__file__).resolve().parents[1] / "data"
    files = {
        "train": data_dir / "train.jsonl",
        "val": data_dir / "val.jsonl",
        "test_locked": data_dir / "test_locked.jsonl",
        "test_memory_sessions": data_dir / "test_memory_sessions.jsonl",
    }
    if not all(p.exists() for p in files.values()):
        return

    splits = {k: _split_sets(load_episodes_jsonl(p)) for k, p in files.items()}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            for field in ("personas", "phrasings", "full_names", "first_names", "timelines", "clean_texts"):
                overlap = splits[a][field] & splits[b][field]
                assert not overlap, f"Persisted JSONL leakage between {a} and {b} in {field}: {overlap}"
