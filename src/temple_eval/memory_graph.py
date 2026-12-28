"""Typed local Mistake-Memory Graph (SQLite-backed) with safe contextual activation."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from metaphone import doublemetaphone

from temple_eval.schema import (
    CollisionGuardEdge,
    Contact,
    PhoneticConfusionEdge,
    TimelineEntry,
)

STOPWORDS = {
    "the", "a", "an", "to", "for", "of", "in", "on", "at", "about", "that", "is", "are",
    "was", "were", "be", "my", "me", "i", "we", "you", "your", "it", "this", "with", "and",
    "or", "not", "just", "quick", "please", "hey", "from", "will", "am", "im", "have", "has",
    "today", "tonight", "now", "before", "after", "get", "put", "add", "take", "send", "text",
    "message", "ping", "tell", "buzz", "note", "log", "save", "set", "remind", "reminder",
    "search", "web", "agent", "task", "whatsapp", "saying", "let", "know", "drop",
}


def normalize_token(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return " ".join(cleaned.split())


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_similarity(a: str, b: str) -> float:
    a_n = normalize_token(a)
    b_n = normalize_token(b)
    if not a_n or not b_n:
        return 0.0
    max_len = max(len(a_n), len(b_n))
    return 1.0 - (_levenshtein(a_n, b_n) / max_len)


def phonetic_match_score(a: str, b: str) -> float:
    """Combined Double Metaphone + normalized Levenshtein similarity in [0, 1]."""
    a_n = normalize_token(a)
    b_n = normalize_token(b)
    if not a_n or not b_n:
        return 0.0
    if a_n == b_n:
        return 1.0
    edit_sim = normalized_similarity(a_n, b_n)
    dm_a = {c for c in doublemetaphone(a_n) if c}
    dm_b = {c for c in doublemetaphone(b_n) if c}
    if dm_a and dm_b and (dm_a & dm_b):
        return max(edit_sim, 0.85)
    # Prefix phonetic agreement
    if dm_a and dm_b and any(ca[:2] == cb[:2] and len(ca) >= 2 and len(cb) >= 2 for ca in dm_a for cb in dm_b):
        return max(edit_sim, min(0.78, edit_sim + 0.18))
    return edit_sim


def _content_tokens(text: str) -> set[str]:
    return {t for t in normalize_token(text).split() if len(t) >= 3 and t not in STOPWORDS}


def timeline_support_by_contact(
    transcript: str,
    contacts: list[Contact],
    timeline: list[TimelineEntry],
) -> dict[str, int]:
    """Count content-word overlaps linking transcript to each contact via timeline + recent_topic."""
    t_tokens = _content_tokens(transcript)
    support: dict[str, int] = {c.id: 0 for c in contacts}
    if not t_tokens:
        return support

    for c in contacts:
        topic_tokens = _content_tokens(c.recent_topic)
        overlap = len(t_tokens & topic_tokens)
        if overlap > 0:
            support[c.id] += overlap

    for entry in timeline:
        entry_tokens = _content_tokens(entry.text) | {normalize_token(tag) for tag in entry.tags if tag}
        overlap = len(t_tokens & entry_tokens)
        if overlap > 0:
            for eid in entry.entity_ids:
                if eid in support:
                    support[eid] += overlap * 2  # Timeline entries carry stronger temporal weight
    return support


class MistakeMemoryGraph:
    """Typed local SQLite graph storing PhoneticConfusionEdge & CollisionGuardEdge."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS phonetic_confusion_edges (
                persona_id TEXT NOT NULL,
                heard_norm TEXT NOT NULL,
                intended_entity_id TEXT NOT NULL,
                intended_name TEXT NOT NULL,
                allowed_tools_json TEXT NOT NULL,
                context_tags_json TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 1,
                confidence REAL NOT NULL DEFAULT 0.90,
                PRIMARY KEY (persona_id, heard_norm, intended_entity_id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS collision_guard_edges (
                persona_id TEXT NOT NULL,
                entity_a TEXT NOT NULL,
                entity_b TEXT NOT NULL,
                entity_a_name TEXT NOT NULL,
                entity_b_name TEXT NOT NULL,
                risk_tier TEXT NOT NULL DEFAULT 'Tier3',
                policy TEXT NOT NULL DEFAULT 'require_disambiguating_context_or_defer',
                PRIMARY KEY (persona_id, entity_a, entity_b)
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def clear_persona(self, persona_id: str) -> None:
        cur = self._conn.cursor()
        cur.execute("DELETE FROM phonetic_confusion_edges WHERE persona_id = ?", (persona_id,))
        cur.execute("DELETE FROM collision_guard_edges WHERE persona_id = ?", (persona_id,))
        self._conn.commit()

    def add_phonetic_confusion(self, edge: PhoneticConfusionEdge) -> None:
        heard_norm = normalize_token(edge.heard_norm)
        if not heard_norm:
            return
        cur = self._conn.cursor()
        cur.execute(
            """
            SELECT count, confidence, allowed_tools_json, context_tags_json
            FROM phonetic_confusion_edges
            WHERE persona_id = ? AND heard_norm = ? AND intended_entity_id = ?
            """,
            (edge.persona_id, heard_norm, edge.intended_entity_id),
        )
        row = cur.fetchone()
        if row:
            new_count = int(row["count"]) + max(1, edge.count)
            new_conf = min(0.99, max(float(row["confidence"]), edge.confidence) + 0.02)
            tools = sorted(set(json.loads(row["allowed_tools_json"])) | set(edge.allowed_tools))
            tags = sorted(set(json.loads(row["context_tags_json"])) | set(edge.context_tags))
            cur.execute(
                """
                UPDATE phonetic_confusion_edges
                SET count = ?, confidence = ?, allowed_tools_json = ?, context_tags_json = ?, intended_name = ?
                WHERE persona_id = ? AND heard_norm = ? AND intended_entity_id = ?
                """,
                (
                    new_count,
                    round(new_conf, 4),
                    json.dumps(tools),
                    json.dumps(tags),
                    edge.intended_name,
                    edge.persona_id,
                    heard_norm,
                    edge.intended_entity_id,
                ),
            )
        else:
            cur.execute(
                """
                INSERT INTO phonetic_confusion_edges (
                    persona_id, heard_norm, intended_entity_id, intended_name,
                    allowed_tools_json, context_tags_json, count, confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edge.persona_id,
                    heard_norm,
                    edge.intended_entity_id,
                    edge.intended_name,
                    json.dumps(edge.allowed_tools),
                    json.dumps(edge.context_tags),
                    edge.count,
                    edge.confidence,
                ),
            )
        self._conn.commit()

    def add_collision_guard(self, edge: CollisionGuardEdge) -> None:
        a, b = edge.entity_a, edge.entity_b
        an, bn = edge.entity_a_name, edge.entity_b_name
        if a > b:
            a, b = b, a
            an, bn = bn, an
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO collision_guard_edges (
                persona_id, entity_a, entity_b, entity_a_name, entity_b_name, risk_tier, policy
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (edge.persona_id, a, b, an, bn, edge.risk_tier, edge.policy),
        )
        self._conn.commit()

    def get_phonetic_edges(self, persona_id: str) -> list[PhoneticConfusionEdge]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM phonetic_confusion_edges WHERE persona_id = ?",
            (persona_id,),
        )
        edges: list[PhoneticConfusionEdge] = []
        for row in cur.fetchall():
            edges.append(
                PhoneticConfusionEdge(
                    persona_id=row["persona_id"],
                    heard_norm=row["heard_norm"],
                    intended_entity_id=row["intended_entity_id"],
                    intended_name=row["intended_name"],
                    allowed_tools=json.loads(row["allowed_tools_json"]),
                    context_tags=json.loads(row["context_tags_json"]),
                    count=int(row["count"]),
                    confidence=float(row["confidence"]),
                )
            )
        return edges

    def get_collision_guards(self, persona_id: str) -> list[CollisionGuardEdge]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM collision_guard_edges WHERE persona_id = ?",
            (persona_id,),
        )
        return [
            CollisionGuardEdge(
                persona_id=row["persona_id"],
                entity_a=row["entity_a"],
                entity_b=row["entity_b"],
                entity_a_name=row["entity_a_name"],
                entity_b_name=row["entity_b_name"],
                risk_tier=row["risk_tier"],
                policy=row["policy"],
            )
            for row in cur.fetchall()
        ]

    def lookup_phonetic_confusions(
        self,
        persona_id: str,
        transcript: str,
        inferred_tool: str | None,
        contacts: list[Contact],
        timeline: list[TimelineEntry],
        candidate_spans: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Safely match PhoneticConfusionEdges with strict tool-type & timeline contradiction guards."""
        edges = self.get_phonetic_edges(persona_id)
        if not edges:
            return []

        norm_text = normalize_token(transcript)
        words = norm_text.split()
        # Generate unigrams + bigrams from transcript (and explicit candidate spans)
        spans: list[str] = list(words)
        for i in range(len(words) - 1):
            spans.append(f"{words[i]} {words[i + 1]}")
        if candidate_spans:
            spans.extend(normalize_token(s) for s in candidate_spans if normalize_token(s))

        # Check timeline support for every contact so we NEVER override a clear timeline match for another contact
        tl_support = timeline_support_by_contact(transcript, contacts, timeline)
        contact_by_id = {c.id: c for c in contacts}

        matches: list[dict[str, Any]] = []
        for edge in edges:
            if edge.intended_entity_id not in contact_by_id:
                continue

            # Check if heard_norm (or close phonetic variant) occurs in transcript spans
            best_span = None
            best_sim = 0.0
            for sp in spans:
                if not sp:
                    continue
                if sp == edge.heard_norm:
                    best_span = sp
                    best_sim = 1.0
                    break
                sim = phonetic_match_score(sp, edge.heard_norm)
                # Require high phonetic fidelity to avoid spurious matches on common words
                if sim >= 0.80 and len(sp) >= 3 and len(edge.heard_norm) >= 3:
                    if sim > best_sim:
                        best_sim = sim
                        best_span = sp

            if not best_span:
                continue

            # Guard 1: Typed tool/intent match (never rewrite a save_note / log_meal / web_search!)
            if inferred_tool is None or inferred_tool not in edge.allowed_tools:
                matches.append(
                    {
                        "edge": edge.model_dump(),
                        "matched_span": best_span,
                        "match_similarity": round(best_sim, 3),
                        "activated": False,
                        "blocked_reason": f"tool_mismatch({inferred_tool} not in {edge.allowed_tools})",
                    }
                )
                continue

            # Guard 2: Timeline contradiction guard
            # If another contact has explicit timeline support (>= 2) AND intended contact has 0 support, block rewrite!
            intended_tl = tl_support.get(edge.intended_entity_id, 0)
            strongest_other_id = None
            strongest_other_tl = 0
            for cid, score in tl_support.items():
                if cid != edge.intended_entity_id and score > strongest_other_tl:
                    strongest_other_tl = score
                    strongest_other_id = cid

            if strongest_other_tl >= 2 and intended_tl == 0:
                other_name = contact_by_id[strongest_other_id].name if strongest_other_id else "other"
                matches.append(
                    {
                        "edge": edge.model_dump(),
                        "matched_span": best_span,
                        "match_similarity": round(best_sim, 3),
                        "activated": False,
                        "blocked_reason": f"timeline_contradiction(timeline_supports={other_name})",
                    }
                )
                continue

            # Guard 3: If the user literally spoke another contact's exact first name AND that contact
            # has timeline support >= intended contact's support, do not rewrite away from them!
            spoken_other_supported = False
            for c in contacts:
                if c.id == edge.intended_entity_id:
                    continue
                first_n = normalize_token(c.name.split()[0])
                if first_n in words and tl_support.get(c.id, 0) >= max(1, intended_tl):
                    spoken_other_supported = True
                    matches.append(
                        {
                            "edge": edge.model_dump(),
                            "matched_span": best_span,
                            "match_similarity": round(best_sim, 3),
                            "activated": False,
                            "blocked_reason": f"direct_contact_timeline_support({c.name})",
                        }
                    )
                    break
            if spoken_other_supported:
                continue

            matches.append(
                {
                    "edge": edge.model_dump(),
                    "matched_span": best_span,
                    "match_similarity": round(best_sim, 3),
                    "activated": True,
                    "blocked_reason": None,
                }
            )

        return matches

    def matching_collision_guards(
        self,
        persona_id: str,
        candidate_ids: set[str],
    ) -> list[CollisionGuardEdge]:
        """Return CollisionGuardEdges where both entities appear in candidate_ids (or one is targeted alongside its collider)."""
        guards = self.get_collision_guards(persona_id)
        return [
            g for g in guards if g.entity_a in candidate_ids and g.entity_b in candidate_ids
        ]

    def export_json(self) -> dict[str, Any]:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM phonetic_confusion_edges")
        phon = [dict(r) for r in cur.fetchall()]
        cur.execute("SELECT * FROM collision_guard_edges")
        coll = [dict(r) for r in cur.fetchall()]
        return {"phonetic_confusion_edges": phon, "collision_guard_edges": coll}
