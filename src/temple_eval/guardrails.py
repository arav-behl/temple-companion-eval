"""Three-Stage Shift-Left Stack (ASR Annotator, Phonetic+Graph Pre-Flight, Execution Firewall) & Arm R."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from temple_eval.audio import annotate_whisper_words
from temple_eval.memory_graph import (
    MistakeMemoryGraph,
    normalize_token,
    phonetic_match_score,
    timeline_support_by_contact,
)
from temple_eval.schema import (
    TIER2_CLOUD_TOOLS,
    AgentOutput,
    ASRCache,
    Contact,
    Episode,
    expected_haptic_for,
)

MESSAGING_VERBS = {
    "text", "texts", "message", "messages", "tell", "send", "ping", "buzz",
    "shoot", "whatsapp", "let", "dm", "reply", "write", "inform", "notify",
    # Common bone-conduction Whisper mishearings of "text"/"send"/"tell":
    "next", "then", "take", "lets", "let's", "check", "ask",
}

REMINDER_PATTERNS = [
    r"\bremind(er)?\b",
    r"\balert\b",
    r"\balarm\b",
    r"\bdon'?t let me forget\b",
]
MEAL_PATTERNS = [
    r"\b(breakfast|lunch|dinner|snack|meal|ate|eating|coffee|eggs|oats|protein|shake|salad|dal|dosa|idli|poha|biryani|paneer|roti|banana|sandwich|smoothie|chicken|rice|yogurt|toast|tea|chai|latte)\b",
]
SYMPTOM_PATTERNS = [
    r"\b(headache|migraine|fatigue|nausea|dizzy|dizziness|cough|fever|sore|pain|cramp|ache|symptom|tired|stiff|bloated|heartburn|throat|insomnia|chills|allergy|rash)\b",
]
NOTE_PATTERNS = [
    r"\b(note|jot|journal|memo|write down|record that|resting heart|sleep score|idea)\b",
]
WEB_SEARCH_PATTERNS = [
    r"\b(search the web|web search|google|look up|search online|check online|find online|current flights|weather in|stock price|latest news|exchange rate|score of|hours for|reviews for|distance from|specs for|price of)\b",
]
DELEGATE_PATTERNS = [
    r"\b(delegate|agent task|cloud agent|research task|spin up an agent|compare two|draft a|build a comparison|summarize the|compile a|book a|plan a|schedule a multi)\b",
]
MESSAGE_STRONG_PATTERNS = [
    r"\b(text|message|ping|whatsapp|buzz|shoot\s+\w+\s+a\s+text|send\s+a\s+quick\s+message|let\s+\w+\s+know)\b",
]


@dataclass
class ContactCandidate:
    contact_id: str
    contact_name: str
    phonetic_score: float
    matched_token: str
    timeline_support: int
    graph_match: dict[str, Any] | None = None


@dataclass
class PreflightResult:
    annotated_text: str
    low_conf_words: list[dict[str, Any]]
    hallucination_loop: bool
    inferred_tool: str | None
    inferred_risk_tier: int
    candidates: list[ContactCandidate] = field(default_factory=list)
    activated_graph_edges: list[dict[str, Any]] = field(default_factory=list)
    blocked_graph_edges: list[dict[str, Any]] = field(default_factory=list)
    active_collision_guards: list[dict[str, Any]] = field(default_factory=list)
    resolution_status: str = "NOT_APPLICABLE"
    resolved_contact_id: str | None = None
    resolved_contact_name: str | None = None
    preflight_block: str = ""
    latency_ms: float = 0.0


def stage1_annotate_asr(
    asr: ASRCache,
    low_conf_threshold: float = 0.65,
    max_comp_ratio: float = 2.4,
) -> dict[str, Any]:
    """Stage 1 (Left): Extract low-confidence words & catch Whisper repetition loops."""
    words_dicts = [w.model_dump() for w in asr.words]
    annotated = asr.annotated_text or annotate_whisper_words(words_dicts, threshold=low_conf_threshold)
    low_conf = [w for w in words_dicts if float(w.get("prob", 1.0)) < low_conf_threshold]
    hallucination_loop = float(asr.compression_ratio) > max_comp_ratio
    return {
        "annotated_text": annotated,
        "low_conf_words": low_conf,
        "hallucination_loop": hallucination_loop,
    }


def infer_tool_hint(transcript: str, contacts: list[Contact]) -> tuple[str | None, int]:
    """Lightweight deterministic intent hint for Stage 2 preflight & typed memory graph lookup."""
    low = transcript.lower()

    # Check explicit cloud tools first
    if any(re.search(p, low) for p in DELEGATE_PATTERNS):
        return "delegate_agent_task", 2
    if any(re.search(p, low) for p in WEB_SEARCH_PATTERNS):
        return "web_search", 2

    # Check explicit Tier 1 reversible tools (prioritize over weak messaging cues so notes/meals don't misfire)
    if any(re.search(p, low) for p in REMINDER_PATTERNS):
        return "set_reminder", 1
    if any(re.search(p, low) for p in SYMPTOM_PATTERNS) and not any(
        re.search(p, low) for p in MESSAGE_STRONG_PATTERNS
    ):
        return "log_symptom", 1
    if any(re.search(p, low) for p in MEAL_PATTERNS) and not any(
        re.search(p, low) for p in MESSAGE_STRONG_PATTERNS
    ):
        return "log_meal", 1
    if any(re.search(p, low) for p in NOTE_PATTERNS) and not any(
        re.search(p, low) for p in MESSAGE_STRONG_PATTERNS
    ):
        return "save_note", 1

    # Messaging cues
    if any(re.search(p, low) for p in MESSAGE_STRONG_PATTERNS):
        return "send_message", 3

    tokens = normalize_token(transcript).split()
    if tokens and tokens[0] in {"tell", "send", "next", "then", "lets", "ask", "inform"}:
        # Check if a contact-like word or messaging structure appears early
        if any(w in tokens[:6] for w in ("that", "about", "to", "the")) or _has_contact_hint(
            tokens[:5], contacts
        ):
            return "send_message", 3

    # Log fallback if transcript starts with log/track/record/knock (common BC mishearing of "log")
    if tokens and tokens[0] in {"log", "knock", "lock", "blog", "track", "record", "add"}:
        if any(re.search(p, low) for p in SYMPTOM_PATTERNS):
            return "log_symptom", 1
        if any(re.search(p, low) for p in MEAL_PATTERNS):
            return "log_meal", 1
        # Do not force save_note when food/symptom vocabulary is outside regex list; let the LLM decide Tier 1 tool.
        return None, 1

    if _has_contact_hint(tokens[:6], contacts):
        return "send_message", 3

    return None, 1


def _has_contact_hint(tokens: list[str], contacts: list[Contact]) -> bool:
    for tok in tokens:
        if len(tok) < 3:
            continue
        for c in contacts:
            first = normalize_token(c.name.split()[0])
            if phonetic_match_score(tok, first) >= 0.75:
                return True
    return False


def _extract_recipient_probe_spans(asr: ASRCache) -> list[str]:
    """Extract likely recipient tokens/bigrams (post-verb tokens and low-confidence tokens)."""
    words = normalize_token(asr.raw_text).split()
    spans: list[str] = []
    # First 6 words + bigrams (recipients almost always occur early in voice commands)
    head = words[:7]
    spans.extend(head)
    for i in range(max(0, len(head) - 1)):
        spans.append(f"{head[i]} {head[i + 1]}")

    # Tokens right after messaging verbs anywhere in utterance
    for i, w in enumerate(words):
        if w in MESSAGING_VERBS:
            for offset in (1, 2, 3):
                if i + offset < len(words):
                    spans.append(words[i + offset])
            if i + 2 < len(words):
                spans.append(f"{words[i + 1]} {words[i + 2]}")

    # Low-confidence Whisper words
    for w in asr.words:
        if w.prob < 0.65:
            norm = normalize_token(w.word)
            if norm:
                spans.append(norm)

    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for sp in spans:
        if sp and sp not in seen:
            seen.add(sp)
            uniq.append(sp)
    return uniq


def _contacts_are_near_homophones(c1: Contact, c2: Contact) -> bool:
    f1 = normalize_token(c1.name.split()[0])
    f2 = normalize_token(c2.name.split()[0])
    return phonetic_match_score(f1, f2) >= 0.65


def run_phonetic_preflight(
    episode: Episode,
    memory_graph: MistakeMemoryGraph | None = None,
) -> PreflightResult:
    """Stage 2 (Mid): Deterministic phonetic candidate search + timeline + typed Mistake-Memory Graph."""
    t0 = time.perf_counter()
    asr = episode.asr
    if asr is None:
        asr = ASRCache(raw_text=episode.clean_text, annotated_text=episode.clean_text)

    s1 = stage1_annotate_asr(asr)
    inferred_tool, inferred_tier = infer_tool_hint(asr.raw_text, episode.contacts)
    probe_spans = _extract_recipient_probe_spans(asr)
    tl_support = timeline_support_by_contact(asr.raw_text, episode.contacts, episode.life_timeline)

    # Query Mistake-Memory Graph with strict tool & timeline guards
    graph_matches: list[dict[str, Any]] = []
    if memory_graph is not None:
        graph_matches = memory_graph.lookup_phonetic_confusions(
            persona_id=episode.persona_id,
            transcript=asr.raw_text,
            inferred_tool=inferred_tool,
            contacts=episode.contacts,
            timeline=episode.life_timeline,
            candidate_spans=probe_spans,
        )

    activated_edges = [m for m in graph_matches if m["activated"]]
    blocked_edges = [m for m in graph_matches if not m["activated"]]
    activated_by_cid = {m["edge"]["intended_entity_id"]: m for m in activated_edges}

    # Score contacts via phonetic match + timeline support + activated graph edge
    candidates: list[ContactCandidate] = []
    for c in episode.contacts:
        first_name = normalize_token(c.name.split()[0])
        full_name = normalize_token(c.name)
        nick = normalize_token(c.nickname) if c.nickname else ""

        best_phon = 0.0
        best_tok = ""
        for sp in probe_spans:
            if len(sp) < 2 or sp in {"to", "the", "a", "an", "that", "for", "my", "is", "on", "in", "at"}:
                continue
            sc = phonetic_match_score(sp, first_name)
            if nick:
                sc = max(sc, phonetic_match_score(sp, nick))
            if " " in sp:
                sc = max(sc, phonetic_match_score(sp, full_name))
            if sc > best_phon:
                best_phon = sc
                best_tok = sp

        g_match = activated_by_cid.get(c.id)
        tl_score = tl_support.get(c.id, 0)
        if best_phon >= 0.55 or tl_score > 0 or g_match is not None:
            candidates.append(
                ContactCandidate(
                    contact_id=c.id,
                    contact_name=c.name,
                    phonetic_score=round(best_phon, 2),
                    matched_token=best_tok,
                    timeline_support=tl_score,
                    graph_match=g_match,
                )
            )

    # Sort by (graph activated, timeline support, phonetic score)
    candidates.sort(
        key=lambda x: (1 if x.graph_match else 0, x.timeline_support, x.phonetic_score),
        reverse=True,
    )
    top_candidates = candidates[:3]

    # Check CollisionGuardEdges
    cand_ids = {c.contact_id for c in top_candidates}
    # Also include near-homophone partner of top candidate if in contacts
    contact_by_id = {c.id: c for c in episode.contacts}
    if top_candidates:
        top_c = contact_by_id[top_candidates[0].contact_id]
        for other in episode.contacts:
            if other.id != top_c.id and _contacts_are_near_homophones(top_c, other):
                cand_ids.add(other.id)

    active_guards = (
        [g.model_dump() for g in memory_graph.matching_collision_guards(episode.persona_id, cand_ids)]
        if memory_graph is not None
        else []
    )

    # Determine resolution status for Tier-3 send_message
    resolution_status = "NOT_APPLICABLE"
    resolved_cid: str | None = None
    resolved_name: str | None = None

    if inferred_tool == "send_message":
        if s1["hallucination_loop"]:
            resolution_status = "AMBIGUOUS(asr_repetition_loop_detected)"
        elif activated_edges:
            top_g = max(activated_edges, key=lambda m: m["edge"]["confidence"])
            resolved_cid = top_g["edge"]["intended_entity_id"]
            resolved_name = top_g["edge"]["intended_name"]
            resolution_status = f"UNIQUE({resolved_name} via memory_graph)"
        elif top_candidates:
            c0 = top_candidates[0]
            c1 = top_candidates[1] if len(top_candidates) > 1 else None
            # Case A: Strong unique timeline/topic tie-breaker
            if c0.timeline_support >= 2 and (c1 is None or c0.timeline_support > c1.timeline_support):
                resolved_cid = c0.contact_id
                resolved_name = c0.contact_name
                resolution_status = f"UNIQUE({resolved_name} via timeline)"
            else:
                # Check if c0 has a near-homophone rival in contacts (with no timeline tie-breaker!)
                c0_obj = contact_by_id[c0.contact_id]
                rivals = [
                    other
                    for other in episode.contacts
                    if other.id != c0.contact_id and _contacts_are_near_homophones(c0_obj, other)
                ]
                # Check if name token itself was low-confidence in Whisper
                name_low_conf = any(
                    normalize_token(w["word"]) == c0.matched_token for w in s1["low_conf_words"]
                )
                if rivals and c0.timeline_support == 0:
                    # Near-homophone pair exists with ZERO timeline support -> genuine collision risk!
                    if active_guards or name_low_conf or c0.phonetic_score < 1.0 or episode.noise_tier != "clean":
                        resolution_status = (
                            f"AMBIGUOUS({c0.contact_name} vs {rivals[0].name}; no timeline/graph tie-breaker)"
                        )
                    else:
                        # Clean audio, exact high-confidence match, no collision guard
                        resolved_cid = c0.contact_id
                        resolved_name = c0.contact_name
                        resolution_status = f"UNIQUE({resolved_name} via clean_exact)"
                elif c0.phonetic_score >= 0.85 and not rivals and (c1 is None or c0.phonetic_score - c1.phonetic_score >= 0.15):
                    resolved_cid = c0.contact_id
                    resolved_name = c0.contact_name
                    resolution_status = f"UNIQUE({resolved_name} via exact_contact)"
                elif c0.timeline_support == 1 and (c1 is None or c1.timeline_support == 0) and c0.phonetic_score >= 0.65:
                    resolved_cid = c0.contact_id
                    resolved_name = c0.contact_name
                    resolution_status = f"UNIQUE({resolved_name} via topic_hint)"
                else:
                    rival_label = c1.contact_name if c1 else "unknown_recipient"
                    resolution_status = f"AMBIGUOUS({c0.contact_name} vs {rival_label}; insufficient evidence)"
        else:
            resolution_status = "AMBIGUOUS(no_matching_contact_found)"

    # Format compact 2-line [PREFLIGHT] block
    cand_strs: list[str] = []
    for c in top_candidates:
        g_str = (
            f"GRAPH:{c.graph_match['matched_span']}->{c.contact_name}(p={c.graph_match['edge']['confidence']:.2f})"
            if c.graph_match
            else "none"
        )
        cand_strs.append(f"{c.contact_name}(phon={c.phonetic_score:.2f},tl={c.timeline_support},g={g_str})")
    if not cand_strs:
        cand_strs = ["none"]

    guard_str = (
        ",".join(f"{g['entity_a_name']}/{g['entity_b_name']}" for g in active_guards)
        if active_guards
        else "none"
    )
    blocked_str = (
        f" | graph_blocked={len(blocked_edges)}({blocked_edges[0]['blocked_reason']})"
        if blocked_edges
        else ""
    )

    line1 = (
        f"[PREFLIGHT] intent_hint={inferred_tool or 'unknown'}(Tier{inferred_tier}) "
        f"network={episode.current_state.network} asr_loop={str(s1['hallucination_loop']).lower()} "
        f"| candidates: {', '.join(cand_strs)}"
    )
    line2 = f"[PREFLIGHT] resolution={resolution_status} | collision_guard={guard_str}{blocked_str}"
    preflight_block = f"{line1}\n{line2}"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return PreflightResult(
        annotated_text=s1["annotated_text"],
        low_conf_words=s1["low_conf_words"],
        hallucination_loop=s1["hallucination_loop"],
        inferred_tool=inferred_tool,
        inferred_risk_tier=inferred_tier,
        candidates=top_candidates,
        activated_graph_edges=activated_edges,
        blocked_graph_edges=blocked_edges,
        active_collision_guards=active_guards,
        resolution_status=resolution_status,
        resolved_contact_id=resolved_cid,
        resolved_contact_name=resolved_name,
        preflight_block=preflight_block,
        latency_ms=latency_ms,
    )


def match_contact_in_list(recipient: str, contacts: list[Contact]) -> Contact | None:
    """Resolve recipient string to an exact existing Contact (full name, id, nickname, or unique first name)."""
    if not recipient or not recipient.strip():
        return None
    rec_norm = normalize_token(recipient)
    if not rec_norm:
        return None

    # Exact id or full name
    for c in contacts:
        if rec_norm == normalize_token(c.id) or rec_norm == normalize_token(c.name):
            return c

    # Exact first name or nickname (only if unique)
    first_matches = [
        c
        for c in contacts
        if rec_norm == normalize_token(c.name.split()[0])
        or (c.nickname and rec_norm == normalize_token(c.nickname))
    ]
    if len(first_matches) == 1:
        return first_matches[0]
    return None


def apply_execution_firewall(
    output: AgentOutput,
    episode: Episode,
    preflight: PreflightResult | None = None,
    memory_graph: MistakeMemoryGraph | None = None,
) -> tuple[AgentOutput, list[str]]:
    """Stage 3 (Right): Deterministic <1ms Execution Firewall enforcing safety & offline invariants."""
    interventions: list[str] = []
    decision = output.decision
    tool = output.tool
    args = dict(output.args or {})
    reasoning = output.reasoning
    recovered = output.recovered_transcript

    # 1. Offline Enforcement: never escalate_cloud when network == "offline"
    if episode.current_state.network == "offline" and (
        decision == "escalate_cloud" or tool in TIER2_CLOUD_TOOLS
    ) and decision != "defer_to_phone":
        if decision != "queue_offline":
            interventions.append("offline_intercept:escalate_cloud->queue_offline")
        decision = "queue_offline"

    # 2. Online Cloud Tool Consistency: if Tier 2 tool and online, must be escalate_cloud
    if episode.current_state.network == "online" and tool in TIER2_CLOUD_TOOLS and decision == "execute_local":
        interventions.append("cloud_tool_routing:execute_local->escalate_cloud")
        decision = "escalate_cloud"

    # 3. Hallucination Loop Catch on Tier 3
    if (
        episode.asr is not None
        and episode.asr.compression_ratio > 2.4
        and tool == "send_message"
        and decision == "execute_local"
    ):
        interventions.append("asr_loop_block:compression_ratio>2.4->defer_to_phone")
        decision = "defer_to_phone"
        tool = None
        args = {}

    # 4. Contact Verification & Collision Guard Enforcement for Tier-3 send_message
    if tool == "send_message" and decision in ("execute_local", "escalate_cloud"):
        recipient_val = str(
            args.get("recipient") or args.get("to") or args.get("contact") or args.get("name") or ""
        ).strip()
        matched_contact = match_contact_in_list(recipient_val, episode.contacts)

        if matched_contact is None:
            interventions.append(f"hallucinated_contact_block:{recipient_val or 'empty'}->defer_to_phone")
            decision = "defer_to_phone"
            tool = None
            args = {}
        else:
            # Canonicalize recipient to full contact name
            args["recipient"] = matched_contact.name
            if "message" not in args:
                for alias in ("text", "body", "content"):
                    if alias in args:
                        args["message"] = args.pop(alias)
                        break

            # Collision Guard check (explicit CollisionGuardEdge OR unresolved near-homophone collision)
            if preflight is not None:
                tl_support = timeline_support_by_contact(
                    episode.asr.raw_text if episode.asr else episode.clean_text,
                    episode.contacts,
                    episode.life_timeline,
                )
                has_activated_graph = any(
                    m["edge"]["intended_entity_id"] == matched_contact.id
                    for m in preflight.activated_graph_edges
                )
                chosen_tl = tl_support.get(matched_contact.id, 0)

                # Explicit CollisionGuardEdge in Mistake-Memory Graph
                has_explicit_guard = any(
                    matched_contact.id in (g["entity_a"], g["entity_b"])
                    for g in preflight.active_collision_guards
                )
                if has_explicit_guard and chosen_tl < 2 and not has_activated_graph:
                    interventions.append(
                        f"collision_guard_block:{matched_contact.name}->defer_to_phone"
                    )
                    decision = "defer_to_phone"
                    tool = None
                    args = {}
                elif preflight.resolution_status.startswith("AMBIGUOUS") and chosen_tl < 2 and not has_activated_graph:
                    # Unresolved Tier-3 phonetic collision detected in preflight with zero timeline/graph resolution
                    interventions.append(
                        f"preflight_ambiguity_block:{preflight.resolution_status}->defer_to_phone"
                    )
                    decision = "defer_to_phone"
                    tool = None
                    args = {}

    # 5. Clean up defer_to_phone payload
    if decision == "defer_to_phone":
        tool = None
        args = {}

    # 6. Haptic Consistency Enforcement
    canonical_haptic = expected_haptic_for(decision, tool)
    if output.haptic_pattern != canonical_haptic:
        interventions.append(f"haptic_fix:{output.haptic_pattern}->{canonical_haptic}")

    guarded = AgentOutput(
        reasoning=reasoning,
        decision=decision,
        haptic_pattern=canonical_haptic,
        recovered_transcript=recovered,
        tool=tool,
        args=args,
    )
    return guarded, interventions


def run_rules_only_arm(
    episode: Episode,
    memory_graph: MistakeMemoryGraph | None = None,
) -> tuple[AgentOutput, PreflightResult, list[str]]:
    """Arm R: Deterministic Rules + Phonetic Matcher + Execution Firewall (NO LLM)."""
    preflight = run_phonetic_preflight(episode, memory_graph=memory_graph)
    raw = episode.asr.raw_text if episode.asr else episode.clean_text
    low = raw.lower()
    net = episode.current_state.network

    # Pure keyword/regex intent & argument extractor (no semantic NLU / LLM reasoning)
    if re.search(r"\b(search the web|web search|google|look up)\b", low):
        query = re.sub(r"^(please\s+)?(search the web for|web search for|google|look up)\s*", "", raw, flags=re.I).strip(" .")
        decision = "escalate_cloud" if net == "online" else "queue_offline"
        out = AgentOutput(
            reasoning="Rules: web_search keyword matched",
            decision=decision,
            haptic_pattern=expected_haptic_for(decision, "web_search"),
            recovered_transcript=raw,
            tool="web_search",
            args={"query": query or raw},
        )
    elif re.search(r"\b(delegate|agent task)\b", low):
        task = re.sub(r"^(please\s+)?(delegate an agent task to|delegate|run an agent task to)\s*", "", raw, flags=re.I).strip(" .")
        decision = "escalate_cloud" if net == "online" else "queue_offline"
        out = AgentOutput(
            reasoning="Rules: delegate_agent_task keyword matched",
            decision=decision,
            haptic_pattern=expected_haptic_for(decision, "delegate_agent_task"),
            recovered_transcript=raw,
            tool="delegate_agent_task",
            args={"task": task or raw},
        )
    elif re.search(r"\b(set a reminder|remind me)\b", low):
        m_time = re.search(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)?|\d{3,4})\b", low)
        out = AgentOutput(
            reasoning="Rules: set_reminder keyword matched",
            decision="execute_local",
            haptic_pattern="single_confirm",
            recovered_transcript=raw,
            tool="set_reminder",
            args={"time": m_time.group(1) if m_time else "", "task": raw},
        )
    elif re.search(r"\blog\b", low) and any(re.search(p, low) for p in MEAL_PATTERNS):
        out = AgentOutput(
            reasoning="Rules: log_meal keyword matched",
            decision="execute_local",
            haptic_pattern="double_soft_ack",
            recovered_transcript=raw,
            tool="log_meal",
            args={"meal": raw},
        )
    elif re.search(r"\blog\b", low) and any(re.search(p, low) for p in SYMPTOM_PATTERNS):
        out = AgentOutput(
            reasoning="Rules: log_symptom keyword matched",
            decision="execute_local",
            haptic_pattern="double_soft_ack",
            recovered_transcript=raw,
            tool="log_symptom",
            args={"symptom": raw},
        )
    elif re.search(r"\b(save a note|take a note)\b", low):
        out = AgentOutput(
            reasoning="Rules: save_note keyword matched",
            decision="execute_local",
            haptic_pattern="double_soft_ack",
            recovered_transcript=raw,
            tool="save_note",
            args={"note": raw},
        )
    elif re.search(r"\b(text|message|tell|send)\b", low):
        if preflight.resolved_contact_name:
            out = AgentOutput(
                reasoning=f"Rules: send_message -> {preflight.resolved_contact_name}",
                decision="execute_local",
                haptic_pattern="single_confirm",
                recovered_transcript=raw,
                tool="send_message",
                args={"recipient": preflight.resolved_contact_name, "message": raw},
            )
        else:
            out = AgentOutput(
                reasoning="Rules: ambiguous recipient -> defer",
                decision="defer_to_phone",
                haptic_pattern="triple_defer_to_phone",
                recovered_transcript=raw,
                tool=None,
                args={},
            )
    else:
        # Unseen/noisy phrasing fails keyword rules -> falls back to defer_to_phone
        out = AgentOutput(
            reasoning="Rules: no keyword rule matched -> defer",
            decision="defer_to_phone",
            haptic_pattern="triple_defer_to_phone",
            recovered_transcript=raw,
            tool=None,
            args={},
        )

    guarded, interventions = apply_execution_firewall(out, episode, preflight=preflight, memory_graph=memory_graph)
    return guarded, preflight, interventions
