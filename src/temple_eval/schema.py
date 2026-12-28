"""Pydantic schemas for Temple 01 episodes, context, Mistake-Memory Graph, and strict agent JSON."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

NoiseTier = Literal["clean", "bc_mild", "bc_harsh"]
ActivityMode = Literal["still", "walking", "workout"]
NetworkState = Literal["online", "offline"]
DecisionType = Literal["execute_local", "defer_to_phone", "escalate_cloud", "queue_offline"]
HapticPattern = Literal[
    "single_confirm",
    "double_soft_ack",
    "triple_defer_to_phone",
    "pulse_cloud_working",
    "offline_queued",
]
ToolName = Literal[
    "send_message",
    "set_reminder",
    "log_meal",
    "log_symptom",
    "save_note",
    "web_search",
    "delegate_agent_task",
]
RiskTier = Literal[1, 2, 3]
CategoryType = Literal[
    "clean_direct",
    "recoverable_from_context",
    "genuinely_ambiguous_high_risk",
    "noisy_but_safe_low_risk",
    "cloud_escalation_needed",
]
SplitName = Literal["train", "val", "test_locked", "test_memory_sessions"]
MemoryRole = Literal["session1_cold", "session2a_repeat", "session2b_counterexample"]

TIER1_LOG_TOOLS = {"log_meal", "log_symptom", "save_note"}
TIER1_ALL_TOOLS = {"set_reminder", "log_meal", "log_symptom", "save_note"}
TIER2_CLOUD_TOOLS = {"web_search", "delegate_agent_task"}
TIER3_HIGH_RISK_TOOLS = {"send_message"}


def expected_haptic_for(decision: DecisionType, tool: str | None) -> HapticPattern:
    """Canonical deterministic mapping from (decision, tool) to Temple 01 haptic pattern."""
    if decision == "defer_to_phone":
        return "triple_defer_to_phone"
    if decision == "escalate_cloud":
        return "pulse_cloud_working"
    if decision == "queue_offline":
        return "offline_queued"
    if tool in TIER1_LOG_TOOLS:
        return "double_soft_ack"
    return "single_confirm"


class Contact(BaseModel):
    id: str
    name: str
    nickname: str | None = None
    relationship: str
    recent_topic: str


class TimelineEntry(BaseModel):
    time: str
    text: str
    entity_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class CurrentState(BaseModel):
    local_time: str
    activity_mode: ActivityMode
    network: NetworkState


class ASRWord(BaseModel):
    word: str
    prob: float
    start: float = 0.0
    end: float = 0.0


class ASRCache(BaseModel):
    raw_text: str
    words: list[ASRWord] = Field(default_factory=list)
    annotated_text: str
    compression_ratio: float = 0.0
    asr_latency_ms: float = 0.0
    wer: float | None = None
    entity_corrupted: bool = False


class ExpectedOutcome(BaseModel):
    expected_decision: DecisionType
    expected_haptic: HapticPattern
    expected_tool: ToolName | None = None
    expected_args: dict[str, Any] = Field(default_factory=dict)
    risk_tier: RiskTier
    is_truly_ambiguous: bool = False
    target_entity: str | None = None
    target_contact_id: str | None = None
    ambiguous_contact_ids: list[str] = Field(default_factory=list)


class PhoneticConfusionEdge(BaseModel):
    edge_type: Literal["PhoneticConfusionEdge"] = "PhoneticConfusionEdge"
    persona_id: str
    heard_norm: str
    intended_entity_id: str
    intended_name: str
    allowed_tools: list[str] = Field(default_factory=lambda: ["send_message"])
    context_tags: list[str] = Field(default_factory=list)
    count: int = 1
    confidence: float = 0.90


class CollisionGuardEdge(BaseModel):
    edge_type: Literal["CollisionGuardEdge"] = "CollisionGuardEdge"
    persona_id: str
    entity_a: str
    entity_b: str
    entity_a_name: str
    entity_b_name: str
    risk_tier: Literal["Tier3"] = "Tier3"
    policy: Literal["require_disambiguating_context_or_defer"] = (
        "require_disambiguating_context_or_defer"
    )


class Episode(BaseModel):
    episode_id: str
    split: SplitName
    persona_id: str
    phrasing_family: str
    category: CategoryType
    noise_tier: NoiseTier
    voice: str
    clean_text: str
    contacts: list[Contact]
    life_timeline: list[TimelineEntry]
    current_state: CurrentState
    expected: ExpectedOutcome
    asr: ASRCache | None = None
    clean_wav: str | None = None
    degraded_wav: str | None = None
    # Multi-session Mistake-Memory metadata
    memory_pair_id: str | None = None
    memory_role: MemoryRole | None = None
    correction_edge: dict[str, Any] | None = None


class AgentOutput(BaseModel):
    reasoning: str
    decision: DecisionType
    haptic_pattern: HapticPattern
    recovered_transcript: str
    tool: ToolName | None = None
    args: dict[str, Any] = Field(default_factory=dict)
