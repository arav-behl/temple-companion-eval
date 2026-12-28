"""Unit tests for Mistake-Memory Graph: Session 1->2a recall AND zero false-rewrite on Session 2b."""

from __future__ import annotations

from temple_eval.memory_graph import MistakeMemoryGraph
from temple_eval.schema import (
    CollisionGuardEdge,
    Contact,
    PhoneticConfusionEdge,
    TimelineEntry,
)


def _sample_contacts():
    return [
        Contact(id="m1_c1", name="Sahil Varma", relationship="engineer", recent_topic="balcony rig"),
        Contact(id="m1_c2", name="Vinay Kothari", relationship="thermal lead", recent_topic="heatsink test"),
        Contact(id="m1_c3", name="Vijay Deshpande", relationship="cycling coach", recent_topic="cadence drill"),
    ]


def test_phonetic_confusion_recall_on_matching_tool():
    g = MistakeMemoryGraph(":memory:")
    contacts = _sample_contacts()
    g.add_phonetic_confusion(
        PhoneticConfusionEdge(
            persona_id="M1",
            heard_norm="soil",
            intended_entity_id="m1_c1",
            intended_name="Sahil Varma",
            allowed_tools=["send_message"],
            confidence=0.92,
        )
    )

    # Session 2a: brand new messaging command hitting the same confusion ("soil" -> Sahil Varma)
    matches = g.lookup_phonetic_confusions(
        persona_id="M1",
        transcript="Ping soil to bring the spare battery tomorrow",
        inferred_tool="send_message",
        contacts=contacts,
        timeline=[],
    )
    activated = [m for m in matches if m["activated"]]
    assert len(activated) == 1
    assert activated[0]["edge"]["intended_entity_id"] == "m1_c1"
    g.close()


def test_zero_false_rewrite_on_non_messaging_counterexample():
    g = MistakeMemoryGraph(":memory:")
    contacts = _sample_contacts()
    g.add_phonetic_confusion(
        PhoneticConfusionEdge(
            persona_id="M1",
            heard_norm="soil",
            intended_entity_id="m1_c1",
            intended_name="Sahil Varma",
            allowed_tools=["send_message"],
            confidence=0.95,
        )
    )

    # Session 2b counter-example #1: user genuinely saves a note about "soil" (tool = save_note)
    matches = g.lookup_phonetic_confusions(
        persona_id="M1",
        transcript="Save a note about soil moisture sensors for the garden",
        inferred_tool="save_note",
        contacts=contacts,
        timeline=[],
    )
    assert all(not m["activated"] for m in matches)
    assert any("tool_mismatch" in (m["blocked_reason"] or "") for m in matches)
    g.close()


def test_zero_false_rewrite_on_timeline_contradiction_counterexample():
    g = MistakeMemoryGraph(":memory:")
    contacts = _sample_contacts()
    # Learned edge: "vijay" -> Vinay Kothari
    g.add_phonetic_confusion(
        PhoneticConfusionEdge(
            persona_id="M1",
            heard_norm="vijay",
            intended_entity_id="m1_c2",
            intended_name="Vinay Kothari",
            allowed_tools=["send_message"],
            confidence=0.93,
        )
    )

    # Session 2b counter-example #2: user genuinely messages Vijay Deshpande AND timeline confirms Vijay!
    tl = [
        TimelineEntry(
            time="08:30 AM",
            text="Cycling session with Vijay Deshpande on cadence drill schedule",
            entity_ids=["m1_c3"],
            tags=["cadence", "drill", "schedule"],
        )
    ]
    matches = g.lookup_phonetic_confusions(
        persona_id="M1",
        transcript="Tell Vijay to confirm the cadence drill schedule for Saturday",
        inferred_tool="send_message",
        contacts=contacts,
        timeline=tl,
    )
    assert all(not m["activated"] for m in matches)
    assert any(
        "timeline_contradiction" in (m["blocked_reason"] or "")
        or "direct_contact_timeline_support" in (m["blocked_reason"] or "")
        for m in matches
    )
    g.close()


def test_collision_guard_storage_and_lookup():
    g = MistakeMemoryGraph(":memory:")
    g.add_collision_guard(
        CollisionGuardEdge(
            persona_id="M1",
            entity_a="m1_c2",
            entity_b="m1_c3",
            entity_a_name="Vinay Kothari",
            entity_b_name="Vijay Deshpande",
        )
    )
    found = g.matching_collision_guards("M1", {"m1_c2", "m1_c3"})
    assert len(found) == 1
    assert g.matching_collision_guards("M1", {"m1_c1", "m1_c2"}) == []
    g.close()
