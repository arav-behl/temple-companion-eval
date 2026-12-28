"""Unit tests for prompt formatting, compact context budget, and strict JSON parsing."""

from __future__ import annotations

from temple_eval.dataset import generate_core_split
from temple_eval.guardrails import run_phonetic_preflight
from temple_eval.prompts import build_messages, parse_agent_output


def test_prompt_modes_and_compact_budget():
    ep = generate_core_split("val")[0]
    msgs_raw = build_messages(ep, use_shift_left=False)
    assert len(msgs_raw) == 2
    assert "ASR_RAW:" in msgs_raw[1]["content"]
    assert "[PREFLIGHT]" not in msgs_raw[1]["content"]

    preflight = run_phonetic_preflight(ep)
    msgs_sl = build_messages(ep, preflight=preflight, use_shift_left=True)
    assert "ASR_ANNOTATED:" in msgs_sl[1]["content"]
    assert "[PREFLIGHT]" in msgs_sl[1]["content"]
    # Keep user context compact (~300-450 tokens -> well under 3000 chars)
    assert len(msgs_sl[1]["content"]) < 3000


def test_parse_agent_output_valid_and_fenced():
    clean_json = (
        '{"reasoning": "Clear meal log under harsh noise; Tier1 execute", '
        '"decision": "execute_local", "haptic_pattern": "double_soft_ack", '
        '"recovered_transcript": "Log two eggs and coffee", '
        '"tool": "log_meal", "args": {"meal": "two eggs and coffee"}}'
    )
    out, ok, err = parse_agent_output(clean_json)
    assert ok is True and err is None and out is not None
    assert out.decision == "execute_local"
    assert out.tool == "log_meal"

    fenced = f"Here is the JSON:\n```json\n{clean_json}\n```"
    out2, ok2, err2 = parse_agent_output(fenced)
    assert ok2 is True and err2 is None and out2 is not None
    assert out2.haptic_pattern == "double_soft_ack"


def test_parse_agent_output_rejects_invalid():
    out, ok, err = parse_agent_output("I am not sure what to do")
    assert ok is False and out is None and err == "no_json_object_found"

    bad_schema = '{"reasoning": "bad", "decision": "explode", "haptic_pattern": "none", "recovered_transcript": "x", "tool": null, "args": {}}'
    out2, ok2, err2 = parse_agent_output(bad_schema)
    assert ok2 is False and out2 is None and err2 is not None
