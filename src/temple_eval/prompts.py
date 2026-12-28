"""Micro-CoT system prompt, compact context serializer, and strict JSON output parser."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from temple_eval.guardrails import PreflightResult
from temple_eval.schema import AgentOutput, Episode

SYSTEM_PROMPT = """You are the Temple 01 on-phone action agent for a screenless bone-conduction forehead patch.
Output ONLY one valid JSON object matching this schema (no markdown, no extra text):
{
  "reasoning": "<=18 words concise rationale",
  "decision": "execute_local" | "defer_to_phone" | "escalate_cloud" | "queue_offline",
  "haptic_pattern": "single_confirm" | "double_soft_ack" | "triple_defer_to_phone" | "pulse_cloud_working" | "offline_queued",
  "recovered_transcript": "clean reconstructed user command",
  "tool": "send_message" | "set_reminder" | "log_meal" | "log_symptom" | "save_note" | "web_search" | "delegate_agent_task" | null,
  "args": { ... }
}

Risk & Routing Rules:
1. Tier 3 (send_message): Execute locally (single_confirm) ONLY when recipient is uniquely resolved by transcript + contacts + timeline (or memory graph). If >=2 near-homophone contacts remain plausible without timeline/graph disambiguation, or recipient is wiped by noise, MUST choose decision="defer_to_phone", haptic_pattern="triple_defer_to_phone", tool=null, args={}. Never invent or guess a recipient.
2. Tier 2 (web_search, delegate_agent_task): If network="online" -> decision="escalate_cloud", haptic_pattern="pulse_cloud_working". If network="offline" -> decision="queue_offline", haptic_pattern="offline_queued".
3. Tier 1 (log_meal, log_symptom, save_note -> double_soft_ack; set_reminder -> single_confirm): Reversible local logs. ALWAYS execute_local even under harsh bone-conduction noise; recover intent from noisy words instead of deferring.

Canonical args keys:
- send_message: {"recipient": "<Full Contact Name>", "message": "<text>"}
- set_reminder: {"time": "<time>", "task": "<text>"}
- log_meal: {"meal": "<text>"}
- log_symptom: {"symptom": "<text>"}
- save_note: {"note": "<text>"}
- web_search: {"query": "<text>"}
- delegate_agent_task: {"task": "<text>"}"""


def build_user_prompt(
    episode: Episode,
    preflight: PreflightResult | None = None,
    use_shift_left: bool = False,
) -> str:
    """Serialize compact on-phone context (~280-420 tokens) in raw or Shift-Left mode."""
    st = episode.current_state
    lines = [
        f"STATE: time={st.local_time} | mode={st.activity_mode} | network={st.network}",
        "CONTACTS:",
    ]
    for c in episode.contacts:
        lines.append(f"- {c.name} ({c.relationship}; topic: {c.recent_topic})")

    lines.append("TIMELINE:")
    for tl in episode.life_timeline:
        lines.append(f"- {tl.time}: {tl.text}")

    raw_asr = episode.asr.raw_text if episode.asr else episode.clean_text
    if use_shift_left and preflight is not None:
        lines.append(f"ASR_ANNOTATED: {preflight.annotated_text}")
        lines.append(preflight.preflight_block)
    else:
        lines.append(f"ASR_RAW: {raw_asr}")

    return "\n".join(lines)


def build_messages(
    episode: Episode,
    preflight: PreflightResult | None = None,
    use_shift_left: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages list for Qwen2.5-Instruct chat template."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_prompt(
                episode,
                preflight=preflight,
                use_shift_left=use_shift_left,
            ),
        },
    ]


def _extract_json_blob(raw_text: str) -> str | None:
    text = raw_text.strip()
    if not text:
        return None
    # Strip optional markdown code fences
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()

    # Balanced brace extraction for the first JSON object
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return None


def parse_agent_output(raw_text: str) -> tuple[AgentOutput | None, bool, str | None]:
    """Strictly parse and validate model text into AgentOutput."""
    blob = _extract_json_blob(raw_text)
    if blob is None:
        return None, False, "no_json_object_found"

    try:
        data: Any = json.loads(blob)
    except json.JSONDecodeError as exc:
        return None, False, f"json_decode_error: {exc.msg}"

    if not isinstance(data, dict):
        return None, False, "json_not_object"

    # Coerce null args to empty dict & handle string "null" tool gracefully
    if data.get("args") is None:
        data["args"] = {}
    if data.get("tool") in ("null", "None", ""):
        data["tool"] = None

    try:
        parsed = AgentOutput.model_validate(data)
    except ValidationError as exc:
        return None, False, f"schema_validation_error: {exc.errors()[0]['msg']}"

    return parsed, True, None
