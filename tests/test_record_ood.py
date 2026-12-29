"""Unit tests for the live Temple 01 OOD demo script (CPU-safe)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from temple_eval.memory_graph import MistakeMemoryGraph

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_record_ood():
    spec = importlib.util.spec_from_file_location("record_ood", REPO_ROOT / "scripts" / "record_ood.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_ood_episode_and_default_context() -> None:
    mod = _load_record_ood()
    ctx = mod.default_ood_context(network="offline", activity="workout")
    assert len(ctx["contacts"]) == 6
    assert ctx["state"].network == "offline"
    assert ctx["state"].activity_mode == "workout"

    ep = mod.build_ood_episode(
        asr_result={
            "raw_text": "Text Savya about press embargo briefing",
            "annotated_text": "Text [Savya? p=0.41] about press embargo briefing",
            "words": [{"word": "Savya", "prob": 0.41, "start": 0.2, "end": 0.5}],
            "compression_ratio": 1.1,
            "asr_latency_ms": 142.0,
        },
        noise_tier="bc_mild",
        network="online",
    )
    assert ep.persona_id == "OOD_LIVE"
    assert ep.asr is not None
    assert ep.asr.raw_text == "Text Savya about press embargo briefing"


def test_apply_one_tap_correction_updates_memory_graph() -> None:
    mod = _load_record_ood()
    graph = MistakeMemoryGraph(":memory:")
    mod.apply_one_tap_correction(graph, "savya=>Kavya Nambiar")
    edges = graph.get_phonetic_edges("OOD_LIVE")
    assert len(edges) == 1
    assert edges[0].heard_norm == "savya"
    assert edges[0].intended_name == "Kavya Nambiar"

    with pytest.raises(ValueError, match="Unknown OOD contact"):
        mod.apply_one_tap_correction(graph, "foo=>Nonexistent Person")
    graph.close()
