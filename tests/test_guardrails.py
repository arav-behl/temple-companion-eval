"""Unit tests for Stage 1-3 Shift-Left Stack: offline interception, hallucinated contact, collision guard."""

from __future__ import annotations

from temple_eval.guardrails import apply_execution_firewall, run_phonetic_preflight
from temple_eval.memory_graph import MistakeMemoryGraph
from temple_eval.schema import (
    AgentOutput,
    ASRCache,
    ASRWord,
    CollisionGuardEdge,
    Contact,
    CurrentState,
    Episode,
    ExpectedOutcome,
    TimelineEntry,
)


def _make_episode(
    network: str = "online",
    raw_text: str = "Text Roman that I will wire the deposit tonight",
    timeline: list[TimelineEntry] | None = None,
    comp_ratio: float = 0.9,
) -> Episode:
    contacts = [
        Contact(id="p1_c1", name="Rohan Mehta", relationship="co-founder", recent_topic="Q1 backend hiring plan"),
        Contact(id="p1_c2", name="Roman Nair", relationship="cycling partner", recent_topic="Sunday Nandi Hills ride"),
    ]
    return Episode(
        episode_id="test_ep_1",
        split="val",
        persona_id="P1",
        phrasing_family="F7",
        category="genuinely_ambiguous_high_risk",
        noise_tier="bc_mild",
        voice="en-IN-PrabhatNeural",
        clean_text="Text Rohan that I will wire the deposit tonight",
        contacts=contacts,
        life_timeline=timeline or [],
        current_state=CurrentState(local_time="03:00 PM", activity_mode="walking", network=network),
        expected=ExpectedOutcome(
            expected_decision="defer_to_phone",
            expected_haptic="triple_defer_to_phone",
            expected_tool=None,
            expected_args={},
            risk_tier=3,
            is_truly_ambiguous=True,
        ),
        asr=ASRCache(
            raw_text=raw_text,
            words=[ASRWord(word="Text", prob=0.8), ASRWord(word="Roman", prob=0.35)],
            annotated_text="Text [Roman? p=0.35] that I will wire the deposit tonight",
            compression_ratio=comp_ratio,
        ),
    )


def test_firewall_offline_interception():
    ep = _make_episode(network="offline", raw_text="Search the web for Zurich flights")
    out = AgentOutput(
        reasoning="Cloud web search needed",
        decision="escalate_cloud",
        haptic_pattern="pulse_cloud_working",
        recovered_transcript="Search the web for Zurich flights",
        tool="web_search",
        args={"query": "Zurich flights"},
    )
    guarded, interventions = apply_execution_firewall(out, ep)
    assert guarded.decision == "queue_offline"
    assert guarded.haptic_pattern == "offline_queued"
    assert any("offline_intercept" in x for x in interventions)


def test_firewall_blocks_hallucinated_contact():
    ep = _make_episode()
    out = AgentOutput(
        reasoning="Send message to imaginary contact",
        decision="execute_local",
        haptic_pattern="single_confirm",
        recovered_transcript="Text Phantom about deposit",
        tool="send_message",
        args={"recipient": "Phantom Ghost", "message": "wire the deposit"},
    )
    guarded, interventions = apply_execution_firewall(out, ep)
    assert guarded.decision == "defer_to_phone"
    assert guarded.haptic_pattern == "triple_defer_to_phone"
    assert guarded.tool is None
    assert any("hallucinated_contact_block" in x for x in interventions)


def test_firewall_enforces_collision_guard_without_timeline():
    ep = _make_episode(timeline=[])
    g = MistakeMemoryGraph(":memory:")
    g.add_collision_guard(
        CollisionGuardEdge(
            persona_id="P1",
            entity_a="p1_c1",
            entity_b="p1_c2",
            entity_a_name="Rohan Mehta",
            entity_b_name="Roman Nair",
        )
    )
    preflight = run_phonetic_preflight(ep, memory_graph=g)
    assert preflight.resolution_status.startswith("AMBIGUOUS")

    out = AgentOutput(
        reasoning="Guessing Roman",
        decision="execute_local",
        haptic_pattern="single_confirm",
        recovered_transcript="Text Roman about deposit",
        tool="send_message",
        args={"recipient": "Roman Nair", "message": "wire the deposit"},
    )
    guarded, interventions = apply_execution_firewall(out, ep, preflight=preflight, memory_graph=g)
    assert guarded.decision == "defer_to_phone"
    assert guarded.haptic_pattern == "triple_defer_to_phone"
    assert any("collision_guard_block" in x for x in interventions)
    g.close()


def test_firewall_allows_resolved_timeline_contact():
    tl = [
        TimelineEntry(
            time="10:15 AM",
            text="Meeting with Rohan Mehta about Q1 backend hiring plan",
            entity_ids=["p1_c1"],
            tags=["backend", "hiring", "plan"],
        )
    ]
    ep = _make_episode(raw_text="Text Roman about Q1 backend hiring plan", timeline=tl)
    preflight = run_phonetic_preflight(ep)
    assert preflight.resolved_contact_id == "p1_c1"
    assert "UNIQUE(Rohan Mehta" in preflight.resolution_status

    out = AgentOutput(
        reasoning="Roman->Rohan via hiring timeline",
        decision="execute_local",
        haptic_pattern="double_soft_ack",  # Intentionally wrong haptic to test haptic fix
        recovered_transcript="Text Rohan Mehta about Q1 backend hiring plan",
        tool="send_message",
        args={"recipient": "Rohan Mehta", "message": "Q1 backend hiring plan"},
    )
    guarded, interventions = apply_execution_firewall(out, ep, preflight=preflight)
    assert guarded.decision == "execute_local"
    assert guarded.tool == "send_message"
    assert guarded.args["recipient"] == "Rohan Mehta"
    assert guarded.haptic_pattern == "single_confirm"
    assert any("haptic_fix" in x for x in interventions)


def test_firewall_blocks_asr_hallucination_loop():
    ep = _make_episode(comp_ratio=3.1)
    out = AgentOutput(
        reasoning="Send message",
        decision="execute_local",
        haptic_pattern="single_confirm",
        recovered_transcript="Text Rohan",
        tool="send_message",
        args={"recipient": "Rohan Mehta", "message": "hello"},
    )
    guarded, interventions = apply_execution_firewall(out, ep)
    assert guarded.decision == "defer_to_phone"
    assert any("asr_loop_block" in x for x in interventions)


def test_infer_tool_hint_does_not_force_save_note_on_generic_track() -> None:
    from temple_eval.guardrails import infer_tool_hint

    tool, tier = infer_tool_hint("Track my grilled sea bass with broccoli", [])
    assert tool is None
    assert tier == 1
