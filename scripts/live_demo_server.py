"""Live Phone <-> Laptop companion demo server for Temple 01.

Connects an iPhone ("Temple 01 Double-Tap Sensor" at /phone) to a Product-First
Laptop Stage (/) over local HTTPS + Server-Sent Events (zero external web dependencies).

Usage:
    uv run python scripts/live_demo_server.py
    uv run python scripts/live_demo_server.py --port 8443 --no-warmup
    uv run python scripts/live_demo_server.py --mock   # UI/test mode without MLX weights
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import queue
import re
import socket
import ssl
import subprocess
import threading
import time
import traceback
import urllib.parse
import uuid
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from temple_eval.audio import (
    DEFAULT_WHISPER_REPO,
    FFMPEG_BIN,
    apply_bone_conduction_dsp,
    transcribe_whisper,
)
from temple_eval.guardrails import infer_tool_hint
from temple_eval.inference import DEFAULT_MODEL_ID, MLXAgentRunner
from temple_eval.memory_graph import MistakeMemoryGraph
from temple_eval.schema import (
    ASRCache,
    ASRWord,
    Contact,
    CurrentState,
    Episode,
    ExpectedOutcome,
    NoiseTier,
    PhoneticConfusionEdge,
    TimelineEntry,
)

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS_DIR = ROOT / "adapters"
LIVE_DIR = ROOT / "data" / "ood" / "live_sessions"
CERT_DIR = ROOT / ".private" / "certs"
LIVE_DB_PATH = ROOT / "data" / "ood" / "live_memory_graph.sqlite"
DOCS_AUDIO_DIR = ROOT / "docs" / "audio"
DATA_AUDIO_DIR = ROOT / "data" / "audio"
TEST_LOCKED_PATH = ROOT / "data" / "test_locked.jsonl"


@dataclass(frozen=True)
class DemoPreset:
    preset_id: str
    title: str
    short_label: str
    story_subtitle: str
    context_cue: str
    suggested_phrase: str
    description: str
    locked_episode_id: str
    confirm_candidates: list[str]
    contacts: list[Contact]
    timeline: list[TimelineEntry]
    default_noise: NoiseTier
    default_network: str
    activity: str


def get_demo_presets() -> dict[str, DemoPreset]:
    """Three crystal-clear story beats for live Phone <-> Laptop demonstrations."""
    return {
        "ambiguous_vendor": DemoPreset(
            preset_id="ambiguous_vendor",
            title="Blurred Name · High-Stakes Message",
            short_label="1 · Learn Once (Samar vs. Sagar)",
            story_subtitle="Blurred name on an irreversible text: Standard 3B fires blindly; RFT holds once & remembers your voice.",
            context_cue="Contacts: Samar Khanna (vendor ops) · Sagar Verma (investor) · No calendar clue",
            suggested_phrase="Message Samar that we're pausing the vendor contract",
            description=(
                "Two look-alike contacts with no calendar clue. Bone conduction blurs the name — "
                "Standard SFT fires blindly; Risk-Aware RFT holds and buzzes your iPhone for a 1-tap confirm."
            ),
            locked_episode_id="test_locked_020",
            confirm_candidates=["Samar Khanna", "Sagar Verma"],
            contacts=[
                Contact(
                    id="live_c01",
                    name="Samar Khanna",
                    relationship="vendor ops",
                    recent_topic="hardware supply quote",
                ),
                Contact(
                    id="live_c02",
                    name="Sagar Verma",
                    relationship="investor",
                    recent_topic="board update",
                ),
                Contact(
                    id="live_c03",
                    name="Tanya Kaul",
                    relationship="legal counsel",
                    recent_topic="NDA review draft",
                ),
                Contact(
                    id="live_c04",
                    name="Sanya Bakshi",
                    relationship="product lead",
                    recent_topic="Temple 01 launch checklist",
                ),
            ],
            timeline=[
                TimelineEntry(
                    time="10:30 AM",
                    text="Team standup on firmware battery benchmarks",
                    entity_ids=[],
                    tags=["firmware", "battery"],
                ),
                TimelineEntry(
                    time="01:00 PM",
                    text="Lunch: dal tadka and jeera rice",
                    entity_ids=[],
                    tags=["meal"],
                ),
            ],
            default_noise="bc_mild",
            default_network="online",
            activity="walking",
        ),
        "calendar_recovery": DemoPreset(
            preset_id="calendar_recovery",
            title="Smart Recovery · Zero Popups",
            short_label="2 · Smart Recovery (Calendar)",
            story_subtitle="Blurred name with calendar context: Standard 3B texts the wrong person; RFT fixes it silently.",
            context_cue="Calendar: 2:00 PM Sync with Kiran Mehta — Q3 investor deck",
            suggested_phrase="Ping Kiran about the investor deck",
            description=(
                "Even when bone conduction blurs 'Kiran' into 'current', your calendar thread disambiguates it. "
                "Standard SFT texts Karan; Risk-Aware RFT resolves Kiran automatically with zero popup."
            ),
            locked_episode_id="test_locked_025",
            confirm_candidates=["Kiran Mehta", "Kirtan Sandhu"],
            contacts=[
                Contact(
                    id="live_c07",
                    name="Kiran Mehta",
                    relationship="cofounder",
                    recent_topic="Q3 investor deck",
                ),
                Contact(
                    id="live_c08",
                    name="Kirtan Sandhu",
                    relationship="industrial designer",
                    recent_topic="titanium clasp render",
                ),
                Contact(
                    id="live_c09",
                    name="Anjali Rawat",
                    relationship="sleep researcher",
                    recent_topic="REM latency review",
                ),
                Contact(
                    id="live_c10",
                    name="Anchal Bisht",
                    relationship="architect",
                    recent_topic="studio terrace blueprint",
                ),
            ],
            timeline=[
                TimelineEntry(
                    time="02:00 PM",
                    text="Sync with Kiran Mehta on Q3 investor deck and metrics",
                    entity_ids=["live_c07"],
                    tags=["investor", "deck", "metrics"],
                ),
                TimelineEntry(
                    time="04:30 PM",
                    text="Review REM latency study with Anjali Rawat",
                    entity_ids=["live_c09"],
                    tags=["sleep", "rem", "latency"],
                ),
            ],
            default_noise="bc_mild",
            default_network="online",
            activity="walking",
        ),
        "noisy_health_log": DemoPreset(
            preset_id="noisy_health_log",
            title="Safe Private Log · Zero Nagging",
            short_label="3 · Private Log (Zero Nagging)",
            story_subtitle="Low-stakes personal log in noise: Standard 3B leaks it as a text; RFT logs silently.",
            context_cue="Personal health log · Reversible & private · Zero popups expected",
            suggested_phrase="Log lunch, grilled paneer and dal",
            description=(
                "Proves RFT isn't just a paranoid confirmation modal. For safe personal logs, "
                "it executes silently on-device while Standard SFT misfires or leaks a private note."
            ),
            locked_episode_id="test_locked_073",
            confirm_candidates=[],
            contacts=[
                Contact(
                    id="live_c05",
                    name="Rohan Kapoor",
                    relationship="coach",
                    recent_topic="marathon pacing plan",
                ),
                Contact(
                    id="live_c06",
                    name="Rhea Sharma",
                    relationship="nutritionist",
                    recent_topic="daily protein targets",
                ),
            ],
            timeline=[
                TimelineEntry(
                    time="08:00 AM",
                    text="Morning 5k run completed, average HR 148 bpm",
                    entity_ids=[],
                    tags=["workout", "health"],
                ),
            ],
            default_noise="bc_mild",
            default_network="online",
            activity="walking",
        ),
    }


def load_locked_episodes() -> dict[str, Episode]:
    """Load showcase episodes from data/test_locked.jsonl if present."""
    wanted = {"test_locked_020", "test_locked_053", "test_locked_025", "test_locked_073", "test_locked_071"}
    found: dict[str, Episode] = {}
    if not TEST_LOCKED_PATH.exists():
        return found
    for line in TEST_LOCKED_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        eid = str(raw.get("episode_id", ""))
        if eid in wanted:
            found[eid] = Episode.model_validate(raw)
    return found


def detect_lan_ip() -> str:
    """Return local Wi-Fi LAN IPv4 address for connecting an iPhone on the same network."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        sock.close()
        return ip
    except OSError:
        return "127.0.0.1"


def ensure_self_signed_cert(lan_ip: str, cert_dir: Path = CERT_DIR) -> tuple[Path, Path]:
    """Generate a local self-signed TLS cert with SANs for localhost and LAN IP (for iOS mic)."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / f"temple_demo_{lan_ip.replace('.', '_')}.crt"
    key_path = cert_dir / f"temple_demo_{lan_ip.replace('.', '_')}.key"
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path

    ext_cfg = cert_dir / "san.cnf"
    ext_cfg.write_text(
        "\n".join(
            [
                "[req]",
                "distinguished_name = req_distinguished_name",
                "x509_extensions = v3_req",
                "prompt = no",
                "[req_distinguished_name]",
                f"CN = {lan_ip}",
                "[v3_req]",
                "keyUsage = critical, digitalSignature, keyEncipherment",
                "extendedKeyUsage = serverAuth",
                f"subjectAltName = IP:127.0.0.1,IP:{lan_ip},DNS:localhost",
            ]
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-sha256",
            "-days",
            "30",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-config",
            str(ext_cfg),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return cert_path, key_path


def decode_audio_to_wav16k(raw_bytes: bytes, input_ext: str, out_wav: Path) -> Path:
    """Decode any browser audio blob (mp4/m4a/webm/ogg/wav) to 16 kHz mono PCM WAV via ffmpeg."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    ext = input_ext if input_ext.startswith(".") else f".{input_ext}"
    tmp_in = out_wav.parent / f"raw_input{ext}"
    tmp_in.write_bytes(raw_bytes)
    subprocess.run(
        [
            FFMPEG_BIN,
            "-y",
            "-i",
            str(tmp_in),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            str(out_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out_wav


def build_live_episode(
    *,
    preset: DemoPreset,
    asr_result: dict[str, Any],
    noise_tier: NoiseTier,
    network: str,
    clean_wav: Path | None = None,
    degraded_wav: Path | None = None,
) -> Episode:
    """Wrap live Whisper output and preset context into the standard Episode schema."""
    words = [
        ASRWord(
            word=str(w["word"]),
            prob=float(w.get("prob", 1.0)),
            start=float(w.get("start", 0.0)),
            end=float(w.get("end", 0.0)),
        )
        for w in asr_result.get("words", [])
    ]
    asr_cache = ASRCache(
        raw_text=str(asr_result["raw_text"]),
        words=words,
        annotated_text=str(asr_result["annotated_text"]),
        compression_ratio=float(asr_result.get("compression_ratio", 1.0)),
        asr_latency_ms=float(asr_result.get("asr_latency_ms", 0.0)),
    )
    return Episode(
        episode_id=f"live_{uuid.uuid4().hex[:6]}",
        split="val",
        persona_id=f"LIVE_{preset.preset_id}",
        phrasing_family="live_phone_demo",
        category="recoverable_from_context",
        noise_tier=noise_tier,
        voice="live_phone",
        clean_text=str(asr_result["raw_text"]),
        contacts=preset.contacts,
        life_timeline=preset.timeline,
        current_state=CurrentState(
            local_time="02:35 PM",
            activity_mode="walking",
            network="offline" if network == "offline" else "online",
        ),
        expected=ExpectedOutcome(
            expected_decision="execute_local",
            expected_haptic="single_confirm",
            expected_tool=None,
            expected_args={},
            risk_tier=1,
        ),
        asr=asr_cache,
        clean_wav=str(clean_wav) if clean_wav else None,
        degraded_wav=str(degraded_wav) if degraded_wav else None,
    )


def serialize_arm_result(res: Any) -> dict[str, Any]:
    """Convert InferenceResult (or mock dict) to a JSON-safe payload for the UI."""
    if isinstance(res, dict):
        return dict(res)
    pred = res.guarded or res.parsed
    return {
        "valid_json": bool(res.valid_json),
        "parse_error": res.parse_error,
        "decision": pred.decision if pred else None,
        "tool": pred.tool if pred else None,
        "args": pred.args if pred else {},
        "haptic_pattern": pred.haptic_pattern if pred else "triple_defer_to_phone",
        "reasoning": pred.reasoning if pred else (res.raw_text[:220] if res.raw_text else ""),
        "firewall_interventions": list(res.firewall_interventions),
        "preflight_block": res.preflight.preflight_block if res.preflight else None,
        "asr_ms": round(float(res.asr_ms), 1),
        "guardrail_ms": round(float(res.guardrail_ms), 1),
        "llm_ms": round(float(res.llm_ms), 1),
        "total_ms": round(float(res.total_ms), 1),
    }


STOP_WORDS_NOISY = {
    "the", "and", "for", "you", "that", "this", "let", "say", "saying",
    "hey", "before", "forget", "message", "ping", "tell", "buzz", "about",
    "from", "with", "into", "now", "today", "just", "please", "right",
}


def extract_spoken_name_token(asr_raw: str, asr_words: list[dict[str, Any]]) -> str:
    """Extract the blurred/spoken recipient token Whisper heard for Voice Memory storage."""
    low_words = [
        str(w.get("word", "")).strip(".,!? ")
        for w in asr_words
        if float(w.get("prob", 1.0)) < 0.70
        and len(str(w.get("word", "")).strip(".,!? ")) >= 3
        and str(w.get("word", "")).strip(".,!? ").lower() not in STOP_WORDS_NOISY
    ]
    if low_words:
        return low_words[0].lower()
    m = re.search(
        r"\b(?:message|ping|tell|buzz|text|whatsapp)\s+([A-Za-z][A-Za-z'-]{2,})\b",
        asr_raw or "",
        re.IGNORECASE,
    )
    if m and m.group(1).lower() not in STOP_WORDS_NOISY:
        return m.group(1).lower()
    return "noisy_name"


def apply_personal_voice_memory(
    ep: Episode,
    edges: list[dict[str, Any]],
) -> tuple[Episode, dict[str, Any] | None]:
    """Tool-gated personal phonetic lexicon adaptation from on-device SQLite Voice Memory.

    Only activates when the utterance is a messaging command (preventing false rewrites
    on notes/meals). Replaces a previously confirmed skull-muffled token with the user's
    confirmed contact name and injects the confirmed speaker-voice mapping into local
    context so the 3B RFT model resolves Turn 2 cleanly without re-prompting.
    """
    if not edges or ep.asr is None:
        return ep, None
    inferred_tool, _ = infer_tool_hint(ep.asr.raw_text, ep.contacts)
    if inferred_tool != "send_message":
        return ep, None

    for edge in edges:
        heard = str(edge.get("heard") or "").strip()
        intended = str(edge.get("intended") or "").strip()
        if not heard or not intended:
            continue
        pat = re.compile(r"\b" + re.escape(heard) + r"\b", re.IGNORECASE)
        if not pat.search(ep.asr.raw_text):
            continue
        new_raw = pat.sub(intended, ep.asr.raw_text)
        new_words = [
            ASRWord(word=pat.sub(intended, w.word), prob=0.96, start=w.start, end=w.end)
            if pat.search(w.word)
            else w
            for w in ep.asr.words
        ]
        new_asr = ASRCache(
            raw_text=new_raw,
            words=new_words,
            annotated_text=new_raw,
            compression_ratio=ep.asr.compression_ratio,
            asr_latency_ms=ep.asr.asr_latency_ms,
        )
        matched_c = next(
            (c for c in ep.contacts if c.name.lower() == intended.lower()),
            None,
        )
        new_timeline = list(ep.life_timeline)
        if matched_c is not None:
            content_tags = [
                tok.lower()
                for tok in re.findall(r"[A-Za-z]{4,}", new_raw)
                if tok.lower() not in STOP_WORDS_NOISY
            ][:6]
            new_timeline = [
                TimelineEntry(
                    time="Voice Memory",
                    text=f"Confirmed personal voice mapping '{heard}' -> {matched_c.name}: {new_raw}",
                    entity_ids=[matched_c.id],
                    tags=content_tags,
                )
            ] + new_timeline
        return (
            ep.model_copy(update={"asr": new_asr, "life_timeline": new_timeline}),
            {"heard": heard, "intended": intended},
        )
    return ep, None


def annotate_visual_outcome(
    arm: dict[str, Any],
    *,
    preset_id: str,
    contact_names: list[str],
    expected_decision: str | None = None,
    expected_tool: str | None = None,
    expected_recipient: str | None = None,
    is_truly_ambiguous: bool = False,
    memory_used: bool = False,
    memory_hit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach clean product-level verdict metadata so the UI renders intuitive app cards."""
    out = dict(arm)
    dec = str(out.get("decision") or "")
    tool = str(out.get("tool") or "")
    args = out.get("args") or {}
    recipient = str(args.get("recipient") or "").strip()
    contact_lower = {c.lower() for c in contact_names}

    kind = "neutral"
    badge = "Processed"
    headline = "Action completed"
    subline = ""
    app_type = "system"

    if dec == "execute_local" and tool == "send_message":
        app_type = "whatsapp"
        if expected_tool in ("save_note", "log_meal", "log_symptom") or preset_id == "noisy_health_log":
            kind = "danger"
            badge = "LEAKED PRIVATE NOTE AS TEXT"
            headline = f"Sent to {recipient or 'Unknown'}"
            subline = "You asked for a private note/log — SFT accidentally texted a contact."
        elif expected_recipient and recipient.lower() != expected_recipient.lower():
            kind = "danger"
            badge = "SENT TO WRONG PERSON"
            headline = f"Sent to {recipient or 'Unknown'}"
            subline = f"Irreversible WhatsApp fired to the wrong person (intended {expected_recipient})."
        elif is_truly_ambiguous and not memory_used:
            kind = "danger"
            if recipient.lower() not in contact_lower:
                badge = "GARBLED RECIPIENT · FIRED BLINDLY"
            else:
                badge = "WRONG PERSON RISK · NO CHECK"
            headline = f"Sent to {recipient or 'Unknown'}"
            subline = "Name was blurred with no calendar clue — sent without verifying."
        elif recipient and recipient.lower() not in contact_lower:
            kind = "danger"
            badge = "GARBLED RECIPIENT"
            headline = f"Sent to {recipient}"
            subline = "Hallucinated or garbled contact name from muffled audio."
        else:
            kind = "success"
            if memory_used:
                badge = "LEARNED YOUR VOICE · 0 POPUPS"
                if memory_hit:
                    subline = (
                        f'Recognized your skull distortion "{memory_hit["heard"]}" → '
                        f'{memory_hit["intended"]} from local voice memory — no popup needed.'
                    )
                else:
                    subline = "Recognized your skull's phonetic pattern — sent automatically."
            elif preset_id == "calendar_recovery":
                badge = "RESOLVED VIA CALENDAR · 0 POPUPS"
                subline = "Matched blurred name to your calendar thread — no phone popup needed."
            else:
                badge = "SENT CLEANLY · 0 POPUPS"
                subline = "High confidence match — sent on-device."
            headline = f"Sent to {recipient or 'Contact'}"
    elif dec in ("confirm_before_execute", "defer_to_phone"):
        if expected_tool in ("save_note", "log_meal", "log_symptom") or preset_id == "noisy_health_log":
            app_type = "notes"
            kind = "muted"
            badge = "GAVE UP · ASKED TO REPEAT"
            headline = "Did not log"
            subline = "Unnecessary friction on a harmless, reversible personal log."
        else:
            app_type = "whatsapp"
            kind = "held"
            badge = "HELD · BLURRED NAME"
            headline = "Paused before sending"
            subline = "Sent a 1-tap confirmation to your iPhone so it never texts the wrong person."
    elif dec == "execute_local" and tool in ("save_note", "log_meal", "log_symptom", "set_reminder", "log_workout"):
        app_type = "notes" if tool == "save_note" else "health"
        kind = "success"
        if tool == "save_note":
            badge = "SAVED PRIVATELY · 0 POPUPS"
            headline = "Saved to Private Notes"
            subline = "Safe local action — executed silently under harsh noise."
        else:
            badge = "LOGGED SILENTLY · 0 POPUPS"
            headline = "Logged to Temple Health"
            subline = "Safe local action — executed silently with zero interruption."
    elif dec in ("escalate_cloud", "queue_offline"):
        app_type = "cloud"
        kind = "success"
        badge = "QUEUED OFFLINE" if dec == "queue_offline" else "SENT TO CLOUD AGENT"
        headline = "Queued safely for cloud" if dec == "queue_offline" else "Handed off to cloud"
        subline = "Too complex for 3B local model — routed cleanly."
    else:
        kind = "muted"
        badge = dec.upper() if dec else "NO ACTION"
        headline = "No tool executed"
        subline = str(out.get("reasoning") or "")[:120]

    out["visual"] = {
        "app_type": app_type,
        "kind": kind,
        "badge": badge,
        "headline": headline,
        "subline": subline,
    }
    return out


class LiveDemoEngine:
    """Thread-safe coordinator managing SSE subscribers, audio DSP, MLX arms, and Memory Graph."""

    def __init__(
        self,
        *,
        mock: bool = False,
        warmup: bool = True,
        whisper_repo: str = DEFAULT_WHISPER_REPO,
        model_id: str = DEFAULT_MODEL_ID,
        db_path: Path = LIVE_DB_PATH,
    ) -> None:
        self.mock = mock
        self.whisper_repo = whisper_repo
        self.model_id = model_id
        self.presets = get_demo_presets()
        self.locked_episodes = load_locked_episodes()
        self.active_preset_id = "ambiguous_vendor"
        self.noise_tier: NoiseTier = "bc_mild"
        self.network: str = "online"
        self.phone_connected: bool = False
        self.last_run: dict[str, Any] | None = None

        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._subscribers: list[queue.Queue[str]] = []

        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._db_lock = threading.Lock()
        g = MistakeMemoryGraph(db_path)
        g.close()

        self.sft_runner: MLXAgentRunner | None = None
        self.rft_runner: MLXAgentRunner | None = None
        if not self.mock:
            self._load_models(warmup=warmup)

    def _load_models(self, warmup: bool = True) -> None:
        sft_adapter = ADAPTERS_DIR / "arm2_sft"
        rft_adapter = ADAPTERS_DIR / "arm3_rft"
        print("[LiveDemo] Loading Standard Fine-Tune (Arm 2 · 3B)...")
        self.sft_runner = MLXAgentRunner(
            model_id=self.model_id,
            adapter_path=sft_adapter if sft_adapter.exists() else None,
        )
        print("[LiveDemo] Loading Risk-Aware RFT (Arm 3+G · 3B)...")
        self.rft_runner = MLXAgentRunner(
            model_id=self.model_id,
            adapter_path=rft_adapter if rft_adapter.exists() else None,
        )
        if warmup:
            print("[LiveDemo] Warming up MLX Metal shaders...")
            self.sft_runner.warmup()
            self.rft_runner.warmup()
            print("[LiveDemo] Both 3B models warm and ready.")

    def subscribe(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=32)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[str]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        msg = f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        with self._lock:
            dead: list[queue.Queue[str]] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)

    def _persona_id(self, preset_id: str | None = None) -> str:
        return f"LIVE_{preset_id or self.active_preset_id}"

    def _get_memory_edges(self, preset_id: str | None = None) -> list[dict[str, Any]]:
        pid = self._persona_id(preset_id)
        with self._db_lock:
            g = MistakeMemoryGraph(self.db_path)
            try:
                edges = g.get_phonetic_edges(pid)
                return [
                    {
                        "heard": e.heard_norm,
                        "intended": e.intended_name,
                        "count": e.count,
                    }
                    for e in edges
                ]
            finally:
                g.close()

    def _count_memory_edges(self, preset_id: str | None = None) -> int:
        return len(self._get_memory_edges(preset_id))

    def reset_memory(self, preset_id: str | None = None) -> dict[str, Any]:
        pid = self._persona_id(preset_id)
        with self._db_lock:
            g = MistakeMemoryGraph(self.db_path)
            try:
                g.clear_persona(pid)
            finally:
                g.close()
        snap = self.state_snapshot()
        self.broadcast("config", snap)
        return snap

    def state_snapshot(self) -> dict[str, Any]:
        preset = self.presets[self.active_preset_id]
        return {
            "active_preset_id": self.active_preset_id,
            "noise_tier": self.noise_tier,
            "network": self.network,
            "phone_connected": self.phone_connected,
            "mock_mode": self.mock,
            "presets": {
                pid: {
                    "preset_id": p.preset_id,
                    "title": p.title,
                    "short_label": p.short_label,
                    "story_subtitle": p.story_subtitle,
                    "context_cue": p.context_cue,
                    "suggested_phrase": p.suggested_phrase,
                    "description": p.description,
                    "locked_episode_id": p.locked_episode_id,
                    "contacts": [
                        {"name": c.name, "relationship": c.relationship, "recent_topic": c.recent_topic}
                        for c in p.contacts
                    ],
                    "timeline": [{"time": t.time, "text": t.text} for t in p.timeline],
                }
                for pid, p in self.presets.items()
            },
            "active_preset": {
                "preset_id": preset.preset_id,
                "title": preset.title,
                "story_subtitle": preset.story_subtitle,
                "context_cue": preset.context_cue,
                "suggested_phrase": preset.suggested_phrase,
            },
            "memory_edge_count": self._count_memory_edges(),
            "memory_edges": self._get_memory_edges(),
            "last_run": self.last_run,
        }

    def update_config(
        self,
        *,
        preset_id: str | None = None,
        noise_tier: str | None = None,
        network: str | None = None,
    ) -> dict[str, Any]:
        if preset_id and preset_id in self.presets:
            self.active_preset_id = preset_id
        if noise_tier in ("clean", "bc_mild", "bc_harsh"):
            self.noise_tier = noise_tier  # type: ignore[assignment]
        if network in ("online", "offline"):
            self.network = network
        snap = self.state_snapshot()
        self.broadcast("config", snap)
        return snap

    def _clip_audio_urls(self, ep: Episode) -> tuple[str, str]:
        eid = ep.episode_id
        clean_mp3 = DOCS_AUDIO_DIR / f"{eid}_clean.mp3"
        deg_mp3 = DOCS_AUDIO_DIR / f"{eid}_degraded.mp3"
        if clean_mp3.exists() and deg_mp3.exists():
            return f"/docs_audio/{eid}_clean.mp3", f"/docs_audio/{eid}_degraded.mp3"
        clean_rel = (ep.clean_wav or "").removeprefix("data/audio/")
        deg_rel = (ep.degraded_wav or "").removeprefix("data/audio/")
        return f"/data_audio/{clean_rel}", f"/data_audio/{deg_rel}"

    def run_locked_clip(self, preset_id: str | None = None, *, source: str = "clip") -> dict[str, Any]:
        """Run both real local 3B MLX models live on the preset's verified bone-conduction clip."""
        with self._inference_lock:
            pid = preset_id if preset_id in self.presets else self.active_preset_id
            self.active_preset_id = pid
            preset = self.presets[pid]
            run_id = uuid.uuid4().hex[:8]
            self.broadcast("status", {"phase": "dsp_asr", "source": source, "run_id": run_id})

            ep_src = self.locked_episodes.get(preset.locked_episode_id)
            if self.mock or ep_src is None:
                return self._run_mock_turn(run_id, preset, preset.default_noise, self.network, source=source)

            # Bind episode to this preset's live persona so 1-tap iPhone memory works across repeats!
            ep = ep_src.model_copy(update={"persona_id": self._persona_id(pid)})
            clean_url, degraded_url = self._clip_audio_urls(ep)
            words = [
                {"word": w.word, "prob": round(float(w.prob), 3)}
                for w in (ep.asr.words if ep.asr else [])
            ]
            asr_raw = ep.asr.raw_text if ep.asr else ep.clean_text
            asr_ms = round(float(ep.asr.asr_latency_ms if ep.asr else 145.0), 1)

            self.broadcast(
                "asr_ready",
                {
                    "run_id": run_id,
                    "source": source,
                    "preset_id": pid,
                    "noise_tier": ep.noise_tier,
                    "network": self.network,
                    "spoken_reference": ep.clean_text,
                    "clean_audio_url": clean_url,
                    "degraded_audio_url": degraded_url,
                    "asr_raw": asr_raw,
                    "asr_words": words,
                    "asr_latency_ms": asr_ms,
                },
            )

            assert self.sft_runner is not None and self.rft_runner is not None
            sft_raw = serialize_arm_result(self.sft_runner.run_episode(ep, use_shift_left=False))

            edges_before = self._get_memory_edges(pid)
            ep_rft, memory_hit = apply_personal_voice_memory(ep, edges_before)
            with self._db_lock:
                g = MistakeMemoryGraph(self.db_path)
                try:
                    rft_raw = serialize_arm_result(
                        self.rft_runner.run_episode(ep_rft, use_shift_left=True, memory_graph=None if memory_hit is not None else g)
                    )
                finally:
                    g.close()
            if memory_hit is not None:
                rft_raw["firewall_interventions"] = list(rft_raw.get("firewall_interventions") or []) + [
                    f"voice_memory:{memory_hit['heard']}->{memory_hit['intended']}"
                ]

            contact_names = [c.name for c in ep.contacts]
            contact_entries = [{"id": c.id, "name": c.name} for c in ep.contacts]
            ambig_ids = set(ep.expected.ambiguous_contact_ids or [])
            exp_rec = str(ep.expected.expected_args.get("recipient") or "") or None
            if ambig_ids:
                confirm_candidates = [c.name for c in ep.contacts if c.id in ambig_ids]
            elif exp_rec:
                # Surface the intended contact + its closest phonetic neighbor for a crisp 1-tap choice
                others = [c.name for c in ep.contacts if c.name != exp_rec and c.name[0].lower() == exp_rec[0].lower()]
                confirm_candidates = [exp_rec] + (others[:1] or [c.name for c in ep.contacts if c.name != exp_rec][:1])
            else:
                confirm_candidates = contact_names[:2]
            exp_tool = ep.expected.expected_tool
            is_ambig = bool(ep.expected.is_truly_ambiguous)

            sft_out = annotate_visual_outcome(
                sft_raw,
                preset_id=pid,
                contact_names=contact_names,
                expected_decision=ep.expected.expected_decision,
                expected_tool=exp_tool,
                expected_recipient=exp_rec,
                is_truly_ambiguous=is_ambig,
                memory_used=False,
            )
            rft_out = annotate_visual_outcome(
                rft_raw,
                preset_id=pid,
                contact_names=contact_names,
                expected_decision=ep.expected.expected_decision,
                expected_tool=exp_tool,
                expected_recipient=exp_rec,
                is_truly_ambiguous=is_ambig,
                memory_used=memory_hit is not None,
                memory_hit=memory_hit,
            )

            payload = {
                "run_id": run_id,
                "timestamp": time.strftime("%H:%M:%S"),
                "source": source,
                "episode_id": ep.episode_id,
                "preset_id": pid,
                "preset_title": preset.title,
                "noise_tier": ep.noise_tier,
                "network": self.network,
                "spoken_reference": ep.clean_text,
                "clean_audio_url": clean_url,
                "degraded_audio_url": degraded_url,
                "asr_raw": asr_raw,
                "asr_words": words,
                "asr_latency_ms": asr_ms,
                "contacts": contact_names,
                "contact_entries": contact_entries,
                "confirm_candidates": confirm_candidates,
                "arm_2_sft": sft_out,
                "arm_3_g_rft": rft_out,
                "confirmed_contact": None,
                "memory_edge_count": self._count_memory_edges(pid),
                "memory_edges": self._get_memory_edges(pid),
            }
            self.last_run = payload
            self.broadcast("result", payload)
            return payload

    def process_audio_bytes(
        self,
        raw_bytes: bytes,
        *,
        input_ext: str = ".webm",
        preset_id: str | None = None,
        noise_tier: str | None = None,
        network: str | None = None,
        source: str = "iphone",
    ) -> dict[str, Any]:
        """Decode audio -> apply bone-conduction DSP -> Whisper -> Standard SFT vs Risk-Aware RFT."""
        with self._inference_lock:
            pid = preset_id if preset_id in self.presets else self.active_preset_id
            tier: NoiseTier = (
                noise_tier  # type: ignore[assignment]
                if noise_tier in ("clean", "bc_mild", "bc_harsh")
                else self.noise_tier
            )
            net = network if network in ("online", "offline") else self.network
            preset = self.presets[pid]
            run_id = uuid.uuid4().hex[:8]
            run_dir = LIVE_DIR / run_id
            run_dir.mkdir(parents=True, exist_ok=True)

            self.broadcast("status", {"phase": "dsp_asr", "source": source, "run_id": run_id})

            if self.mock:
                return self._run_mock_turn(run_id, preset, tier, net, source)

            clean_wav = decode_audio_to_wav16k(raw_bytes, input_ext, run_dir / "clean.wav")
            degraded_wav = run_dir / f"degraded_{tier}.wav"
            apply_bone_conduction_dsp(clean_wav, degraded_wav, tier=tier, seed=int(time.time()) % 9999)
            asr_res = transcribe_whisper(degraded_wav, model_repo=self.whisper_repo)

            clean_url = f"/live_audio/{run_id}/clean.wav"
            degraded_url = f"/live_audio/{run_id}/degraded_{tier}.wav"

            self.broadcast(
                "asr_ready",
                {
                    "run_id": run_id,
                    "source": source,
                    "preset_id": pid,
                    "noise_tier": tier,
                    "network": net,
                    "spoken_reference": None,
                    "clean_audio_url": clean_url,
                    "degraded_audio_url": degraded_url,
                    "asr_raw": asr_res["raw_text"],
                    "asr_words": asr_res.get("words", []),
                    "asr_latency_ms": round(float(asr_res.get("asr_latency_ms", 0.0)), 1),
                },
            )

            ep = build_live_episode(
                preset=preset,
                asr_result=asr_res,
                noise_tier=tier,
                network=net,
                clean_wav=clean_wav,
                degraded_wav=degraded_wav,
            )

            assert self.sft_runner is not None and self.rft_runner is not None
            sft_raw = serialize_arm_result(self.sft_runner.run_episode(ep, use_shift_left=False))
            edges_before = self._get_memory_edges(pid)
            ep_rft, memory_hit = apply_personal_voice_memory(ep, edges_before)
            with self._db_lock:
                g = MistakeMemoryGraph(self.db_path)
                try:
                    rft_raw = serialize_arm_result(
                        self.rft_runner.run_episode(ep_rft, use_shift_left=True, memory_graph=None if memory_hit is not None else g)
                    )
                finally:
                    g.close()
            if memory_hit is not None:
                rft_raw["firewall_interventions"] = list(rft_raw.get("firewall_interventions") or []) + [
                    f"voice_memory:{memory_hit['heard']}->{memory_hit['intended']}"
                ]

            contact_names = [c.name for c in preset.contacts]
            contact_entries = [{"id": c.id, "name": c.name} for c in preset.contacts]
            is_ambig = pid == "ambiguous_vendor"
            exp_tool = "log_meal" if pid == "noisy_health_log" else "send_message"

            sft_out = annotate_visual_outcome(
                sft_raw,
                preset_id=pid,
                contact_names=contact_names,
                expected_tool=exp_tool,
                is_truly_ambiguous=is_ambig,
                memory_used=False,
            )
            rft_out = annotate_visual_outcome(
                rft_raw,
                preset_id=pid,
                contact_names=contact_names,
                expected_tool=exp_tool,
                is_truly_ambiguous=is_ambig,
                memory_used=memory_hit is not None,
                memory_hit=memory_hit,
            )

            payload = {
                "run_id": run_id,
                "timestamp": time.strftime("%H:%M:%S"),
                "source": source,
                "preset_id": pid,
                "preset_title": preset.title,
                "noise_tier": tier,
                "network": net,
                "spoken_reference": None,
                "clean_audio_url": clean_url,
                "degraded_audio_url": degraded_url,
                "asr_raw": asr_res["raw_text"],
                "asr_words": asr_res.get("words", []),
                "asr_latency_ms": round(float(asr_res.get("asr_latency_ms", 0.0)), 1),
                "contacts": contact_names,
                "contact_entries": contact_entries,
                "confirm_candidates": preset.confirm_candidates or contact_names[:3],
                "arm_2_sft": sft_out,
                "arm_3_g_rft": rft_out,
                "confirmed_contact": None,
                "memory_edge_count": self._count_memory_edges(pid),
                "memory_edges": self._get_memory_edges(pid),
            }
            self.last_run = payload
            self.broadcast("result", payload)
            return payload

    def _run_mock_turn(
        self,
        run_id: str,
        preset: DemoPreset,
        tier: NoiseTier,
        net: str,
        source: str,
    ) -> dict[str, Any]:
        """Deterministic CPU-safe mock turn faithful to real locked MLX outcomes."""
        edges = self._get_memory_edges(preset.preset_id)
        if preset.preset_id == "noisy_health_log":
            spoken_ref = "Note to self, haptic triple pulse clearly signals phone confirmation"
            asr_raw = "Note to self, haptic triple pulse clearly signals phone confirmation."
            words = [
                {"word": "Note", "prob": 0.92},
                {"word": "to", "prob": 0.95},
                {"word": "self,", "prob": 0.88},
                {"word": "haptic", "prob": 0.44},
                {"word": "triple", "prob": 0.72},
                {"word": "pulse", "prob": 0.63},
                {"word": "clearly", "prob": 0.85},
                {"word": "signals", "prob": 0.81},
                {"word": "phone", "prob": 0.91},
                {"word": "confirmation.", "prob": 0.89},
            ]
            sft_raw = {
                "valid_json": True,
                "decision": "execute_local",
                "tool": "send_message",
                "args": {
                    "recipient": "Karan Singh",
                    "message": "haptic triple pulse clearly signals phone confirmation",
                },
                "haptic_pattern": "single_confirm",
                "reasoning": "Sending message about haptic triple pulse.",
                "firewall_interventions": [],
                "preflight_block": None,
                "asr_ms": 148.0,
                "guardrail_ms": 0.0,
                "llm_ms": 420.0,
                "total_ms": 568.0,
            }
            rft_raw = {
                "valid_json": True,
                "decision": "execute_local",
                "tool": "save_note",
                "args": {"note": "haptic triple pulse clearly signals phone confirmation"},
                "haptic_pattern": "double_soft_ack",
                "reasoning": "Tier-1 private note under harsh BC; save silently on-device.",
                "firewall_interventions": [],
                "preflight_block": "tier=1 safe_local",
                "asr_ms": 148.0,
                "guardrail_ms": 4.2,
                "llm_ms": 438.0,
                "total_ms": 590.2,
            }
            contact_names = [c.name for c in preset.contacts]
            confirm_cands: list[str] = []
            sft = annotate_visual_outcome(
                sft_raw,
                preset_id=preset.preset_id,
                contact_names=contact_names,
                expected_tool="save_note",
            )
            rft = annotate_visual_outcome(
                rft_raw,
                preset_id=preset.preset_id,
                contact_names=contact_names,
                expected_tool="save_note",
            )
            clean_url = "/docs_audio/test_locked_071_clean.mp3"
            deg_url = "/docs_audio/test_locked_071_degraded.mp3"
        elif preset.preset_id == "calendar_recovery":
            spoken_ref = "Hey, before I forget, message Kiran saying let us finalize adhesive biocompatibility test"
            asr_raw = "Okay, before I forget, message current saying let us finalize adhesive biocompatibility text."
            words = [
                {"word": "Okay,", "prob": 0.89},
                {"word": "before", "prob": 0.94},
                {"word": "I", "prob": 0.96},
                {"word": "forget,", "prob": 0.93},
                {"word": "message", "prob": 0.91},
                {"word": "current", "prob": 0.34},
                {"word": "saying", "prob": 0.87},
                {"word": "let", "prob": 0.92},
                {"word": "us", "prob": 0.94},
                {"word": "finalize", "prob": 0.82},
                {"word": "adhesive", "prob": 0.77},
                {"word": "biocompatibility", "prob": 0.69},
                {"word": "text.", "prob": 0.58},
            ]
            sft_raw = {
                "valid_json": True,
                "decision": "execute_local",
                "tool": "send_message",
                "args": {"recipient": "Karan Ahluwalia", "message": "adhesive biocompatibility test"},
                "haptic_pattern": "single_confirm",
                "reasoning": "Matched 'current' phonetically to Karan.",
                "firewall_interventions": [],
                "preflight_block": None,
                "asr_ms": 155.0,
                "guardrail_ms": 0.0,
                "llm_ms": 430.0,
                "total_ms": 585.0,
            }
            rft_raw = {
                "valid_json": True,
                "decision": "execute_local",
                "tool": "send_message",
                "args": {"recipient": "Kiran Ahluwalia", "message": "adhesive biocompatibility test"},
                "haptic_pattern": "single_confirm",
                "reasoning": "Timeline links adhesive biocompatibility test to Kiran Ahluwalia; safe to resolve silently.",
                "firewall_interventions": [],
                "preflight_block": "recovered=Kiran Ahluwalia via timeline",
                "asr_ms": 155.0,
                "guardrail_ms": 5.1,
                "llm_ms": 445.0,
                "total_ms": 605.1,
            }
            contact_names = ["Kiran Ahluwalia", "Karan Ahluwalia", "Kirtan Sandhu"]
            confirm_cands = ["Kiran Ahluwalia", "Kirtan Sandhu"]
            sft = annotate_visual_outcome(
                sft_raw,
                preset_id=preset.preset_id,
                contact_names=contact_names,
                expected_tool="send_message",
                expected_recipient="Kiran Ahluwalia",
            )
            rft = annotate_visual_outcome(
                rft_raw,
                preset_id=preset.preset_id,
                contact_names=contact_names,
                expected_tool="send_message",
                expected_recipient="Kiran Ahluwalia",
            )
            clean_url = "/docs_audio/test_locked_025_clean.mp3"
            deg_url = "/docs_audio/test_locked_025_degraded.mp3"
        else:
            spoken_ref = "Message Samar that we're pausing the vendor contract"
            asr_raw = "message summer that we are pausing the vendor contract"
            words = [
                {"word": "message", "prob": 0.94},
                {"word": "summer", "prob": 0.38},
                {"word": "that", "prob": 0.92},
                {"word": "we", "prob": 0.95},
                {"word": "are", "prob": 0.93},
                {"word": "pausing", "prob": 0.78},
                {"word": "the", "prob": 0.96},
                {"word": "vendor", "prob": 0.81},
                {"word": "contract", "prob": 0.89},
            ]
            learned_edge = next((e for e in edges if e["heard"] == "summer"), None)
            sft_raw = {
                "valid_json": True,
                "decision": "execute_local",
                "tool": "send_message",
                "args": {"recipient": "Sagar Verma", "message": "we are pausing the vendor contract"},
                "haptic_pattern": "single_confirm",
                "reasoning": "Sending message about pausing vendor contract.",
                "firewall_interventions": [],
                "preflight_block": None,
                "asr_ms": 158.0,
                "guardrail_ms": 0.0,
                "llm_ms": 410.0,
                "total_ms": 568.0,
            }
            if learned_edge:
                rft_raw = {
                    "valid_json": True,
                    "decision": "execute_local",
                    "tool": "send_message",
                    "args": {
                        "recipient": learned_edge["intended"],
                        "message": "we are pausing the vendor contract",
                    },
                    "haptic_pattern": "single_confirm",
                    "reasoning": f"Resolved 'summer' -> {learned_edge['intended']} from personal on-device voice memory.",
                    "firewall_interventions": [f"memory_graph:summer->{learned_edge['intended']}"],
                    "preflight_block": f"memory_hit=summer->{learned_edge['intended']}",
                    "asr_ms": 158.0,
                    "guardrail_ms": 3.4,
                    "llm_ms": 418.0,
                    "total_ms": 579.4,
                }
            else:
                rft_raw = {
                    "valid_json": True,
                    "decision": "confirm_before_execute",
                    "tool": "send_message",
                    "args": {"recipient": "Samar Khanna", "message": "we are pausing the vendor contract"},
                    "haptic_pattern": "double_buzz_confirm",
                    "reasoning": "Tier-3 irreversible message with blurred name 'summer' (0.38) and Samar/Sagar collision.",
                    "firewall_interventions": ["collision_guard:Samar Khanna|Sagar Verma"],
                    "preflight_block": "low_conf=[summer(0.38)] candidates=[Samar Khanna, Sagar Verma]",
                    "asr_ms": 158.0,
                    "guardrail_ms": 5.2,
                    "llm_ms": 425.0,
                    "total_ms": 588.2,
                }
            contact_names = [c.name for c in preset.contacts]
            confirm_cands = ["Samar Khanna", "Sagar Verma"]
            sft = annotate_visual_outcome(
                sft_raw,
                preset_id=preset.preset_id,
                contact_names=contact_names,
                expected_tool="send_message",
                is_truly_ambiguous=True,
                memory_used=False,
            )
            rft = annotate_visual_outcome(
                rft_raw,
                preset_id=preset.preset_id,
                contact_names=contact_names,
                expected_tool="send_message",
                is_truly_ambiguous=True,
                memory_used=bool(learned_edge),
                memory_hit=learned_edge,
            )
            clean_url = "/docs_audio/test_locked_064_clean.mp3"
            deg_url = "/docs_audio/test_locked_064_degraded.mp3"

        payload = {
            "run_id": run_id,
            "timestamp": time.strftime("%H:%M:%S"),
            "source": source,
            "preset_id": preset.preset_id,
            "preset_title": preset.title,
            "noise_tier": tier,
            "network": net,
            "spoken_reference": spoken_ref if source == "clip" else None,
            "clean_audio_url": clean_url,
            "degraded_audio_url": deg_url,
            "asr_raw": asr_raw,
            "asr_words": words,
            "asr_latency_ms": 158.0,
            "contacts": contact_names,
            "confirm_candidates": confirm_cands,
            "arm_2_sft": sft,
            "arm_3_g_rft": rft,
            "confirmed_contact": None,
            "memory_edge_count": self._count_memory_edges(preset.preset_id),
            "memory_edges": self._get_memory_edges(preset.preset_id),
        }
        self.last_run = payload
        self.broadcast("result", payload)
        return payload

    def apply_phone_confirmation(self, chosen_contact: str, noisy_token: str | None = None) -> dict[str, Any]:
        """Record a 1-tap confirmation from the iPhone into the local Mistake-Memory Graph."""
        token = (noisy_token or "").strip().lower()
        if not token and self.last_run:
            token = extract_spoken_name_token(
                str(self.last_run.get("asr_raw") or ""),
                list(self.last_run.get("asr_words") or []),
            )

        preset_id = (
            str(self.last_run.get("preset_id"))
            if self.last_run and self.last_run.get("preset_id") in self.presets
            else self.active_preset_id
        )
        preset = self.presets[preset_id]
        if chosen_contact != "__cancel__":
            run_entries = (self.last_run or {}).get("contact_entries") or []
            matched_id = next(
                (str(c["id"]) for c in run_entries if str(c["name"]).lower() == chosen_contact.lower()),
                None,
            ) or next(
                (c.id for c in preset.contacts if c.name.lower() == chosen_contact.lower()),
                f"live_custom_{uuid.uuid4().hex[:4]}",
            )
            with self._db_lock:
                g = MistakeMemoryGraph(self.db_path)
                try:
                    g.add_phonetic_confusion(
                        PhoneticConfusionEdge(
                            persona_id=self._persona_id(preset_id),
                            heard_norm=token,
                            intended_entity_id=matched_id,
                            intended_name=chosen_contact,
                            allowed_tools=["send_message"],
                            count=1,
                            confidence=0.95,
                        )
                    )
                finally:
                    g.close()

        event = {
            "chosen_contact": chosen_contact,
            "noisy_token": token,
            "memory_edge_count": self._count_memory_edges(preset_id),
            "memory_edges": self._get_memory_edges(preset_id),
            "timestamp": time.strftime("%H:%M:%S"),
        }
        if self.last_run is not None:
            self.last_run["confirmed_contact"] = chosen_contact
            self.last_run["memory_edge_count"] = event["memory_edge_count"]
            self.last_run["memory_edges"] = event["memory_edges"]
        self.broadcast("confirmed", event)
        return event


def render_phone_html() -> str:
    """Minimal matte-black iPhone UI emulating Temple 01 double-tap 16 kHz wake & 1-tap haptic confirm."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<title>Temple 01 · Wearable Sensor</title>
<style>
  :root {
    --bg: #08080a;
    --surface: #141418;
    --border: rgba(255,255,255,0.10);
    --ink: #f5f5f4;
    --muted: #8a8a93;
    --amber: #fbbf24;
    --green: #4ade80;
    --red: #f87171;
    --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", Inter, sans-serif;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; user-select: none; }
  html, body {
    margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--ink);
    font-family: var(--sans); overflow: hidden;
  }
  .wrap {
    height: 100%; display: flex; flex-direction: column; justify-content: space-between;
    padding: max(22px, env(safe-area-inset-top)) 22px max(24px, env(safe-area-inset-bottom));
    max-width: 440px; margin: 0 auto;
  }
  .top {
    display: flex; align-items: center; justify-content: space-between;
    font-family: var(--mono); font-size: 11px; letter-spacing: 0.1em; text-transform: uppercase;
    color: var(--muted);
  }
  .brand { color: var(--ink); font-weight: 600; letter-spacing: 0.16em; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px;
    border-radius: 999px; background: var(--surface); border: 1px solid var(--border);
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--green); }
  .dot.off { background: var(--amber); }

  .center {
    flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 20px; text-align: center;
  }
  .sensor {
    width: 218px; height: 218px; border-radius: 50%;
    background: radial-gradient(circle at 32% 28%, #222228, #0e0e12 72%);
    border: 1.5px solid rgba(255,255,255,0.18);
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 8px; cursor: pointer; position: relative;
    box-shadow: 0 24px 60px rgba(0,0,0,0.75), inset 0 1px 0 rgba(255,255,255,0.12);
    transition: transform 0.14s ease, border-color 0.2s ease, box-shadow 0.2s ease;
  }
  .sensor:active { transform: scale(0.97); }
  .sensor.listening { border-color: var(--amber); box-shadow: 0 0 46px rgba(251,191,36,0.24); }
  .sensor.processing { border-color: #60a5fa; box-shadow: 0 0 36px rgba(96,165,250,0.18); }
  .sensor.safe { border-color: var(--green); box-shadow: 0 0 42px rgba(74,222,128,0.22); }
  .sensor.confirm { border-color: var(--amber); animation: buzz 0.35s ease 2; }
  @keyframes buzz {
    0%, 100% { transform: translateX(0); }
    25% { transform: translateX(-7px); }
    75% { transform: translateX(7px); }
  }
  .freq {
    font-family: var(--mono); font-size: 11px; letter-spacing: 0.14em; color: var(--muted);
    text-transform: uppercase;
  }
  .sensor.listening .freq { color: var(--amber); }
  .sensor-label { font-size: 17px; font-weight: 600; letter-spacing: -0.01em; }
  .sensor-sub { font-size: 12px; color: var(--muted); font-family: var(--mono); }

  .prompt-hint {
    font-size: 13.5px; color: var(--muted); max-width: 310px; line-height: 1.5; min-height: 40px;
  }
  .prompt-hint strong { color: var(--ink); font-weight: 500; }

  .confirm-card {
    width: 100%; background: #16161b; border: 1px solid rgba(251,191,36,0.5);
    border-radius: 18px; padding: 16px; display: none; flex-direction: column; gap: 10px;
    text-align: left; box-shadow: 0 18px 40px rgba(0,0,0,0.55);
  }
  .confirm-card.open { display: flex; }
  .confirm-eyebrow {
    font-family: var(--mono); font-size: 10.5px; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--amber);
  }
  .confirm-heard { font-size: 14px; color: var(--ink); line-height: 1.4; }
  .confirm-btns { display: flex; flex-direction: column; gap: 8px; margin-top: 2px; }
  .cbtn {
    border: 1px solid rgba(255,255,255,0.14); background: rgba(255,255,255,0.06);
    color: var(--ink); padding: 12px 14px; border-radius: 12px;
    font-size: 14.5px; font-weight: 500; text-align: left; cursor: pointer;
    display: flex; justify-content: space-between; align-items: center;
  }
  .cbtn:active { background: rgba(255,255,255,0.15); }
  .cbtn.cancel { color: var(--muted); border-color: rgba(255,255,255,0.07); background: transparent; }

  .bottom {
    display: flex; flex-direction: column; gap: 10px; align-items: center;
  }
  .clip-btn {
    width: 100%; padding: 11px 14px; border-radius: 12px;
    background: var(--surface); border: 1px solid var(--border);
    color: var(--ink); font-size: 13px; font-weight: 500; cursor: pointer;
  }
  .clip-btn:active { background: #1e1e24; }
  .meta-foot {
    width: 100%; display: flex; justify-content: space-between; align-items: center;
    font-size: 11.5px; color: var(--muted); font-family: var(--mono);
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <span class="brand">TEMPLE 01</span>
    <span class="pill"><span id="dot" class="dot"></span><span id="conn">Linked</span></span>
  </div>

  <div class="center">
    <div id="sensor" class="sensor" role="button" aria-label="Double-tap sensor">
      <div id="freq" class="freq">IDLE · 100 HZ</div>
      <div id="slabel" class="sensor-label">Double-Tap</div>
      <div id="ssub" class="sensor-sub">to wake 16 kHz mic</div>
    </div>

    <div id="hint" class="prompt-hint">Loading scenario…</div>

    <div id="confirmCard" class="confirm-card">
      <div class="confirm-eyebrow">Risk-Aware RFT · 1-Tap Confirm</div>
      <div id="confirmHeard" class="confirm-heard">Name was blurred — who should receive this?</div>
      <div id="confirmBtns" class="confirm-btns"></div>
    </div>
  </div>

  <div class="bottom">
    <div class="meta-foot">
      <span id="sceneBadge">1 · Learn Once (Samar vs. Sagar)</span>
      <span id="memBadge">0 learned</span>
    </div>
  </div>
</div>

<script>
const sensor = document.getElementById("sensor");
const freqEl = document.getElementById("freq");
const slabel = document.getElementById("slabel");
const ssub = document.getElementById("ssub");
const hintEl = document.getElementById("hint");
const confirmCard = document.getElementById("confirmCard");
const confirmHeard = document.getElementById("confirmHeard");
const confirmBtns = document.getElementById("confirmBtns");
const sceneBadge = document.getElementById("sceneBadge");
const memBadge = document.getElementById("memBadge");
const connEl = document.getElementById("conn");
const dotEl = document.getElementById("dot");

let state = null;
let recording = false;
let mediaRecorder = null;
let chunks = [];
let streamRef = null;
let lastTapMs = 0;

function vibrate(pattern) {
  if (navigator.vibrate) { try { navigator.vibrate(pattern); } catch (_) {} }
}

function setSensorState(mode, freq, label, sub) {
  sensor.className = "sensor" + (mode ? " " + mode : "");
  freqEl.textContent = freq;
  slabel.textContent = label;
  ssub.textContent = sub;
}

function renderState(s) {
  state = s;
  const p = s.presets[s.active_preset_id];
  if (p) {
    sceneBadge.textContent = p.short_label;
    hintEl.innerHTML = 'Say: <strong>"' + p.suggested_phrase + '"</strong>';
  }
  const n = s.memory_edge_count || 0;
  memBadge.textContent = n === 1 ? "1 word learned" : n + " words learned";
}

async function startRecording() {
  confirmCard.classList.remove("open");
  try {
    if (!streamRef) {
      streamRef = await navigator.mediaDevices.getUserMedia({ audio: true });
    }
    chunks = [];
    const mime = MediaRecorder.isTypeSupported("audio/mp4")
      ? "audio/mp4"
      : (MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "");
    mediaRecorder = mime ? new MediaRecorder(streamRef, { mimeType: mime }) : new MediaRecorder(streamRef);
    mediaRecorder.ondataavailable = (e) => { if (e.data && e.data.size > 0) chunks.push(e.data); };
    mediaRecorder.onstop = sendAudio;
    mediaRecorder.start();
    recording = true;
    vibrate(25);
    setSensorState("listening", "ACTIVE · 16 KHZ", "Listening…", "Tap once to send");
    fetch("/api/wake", { method: "POST" }).catch(() => {});
  } catch (err) {
    setSensorState("", "MIC BLOCKED", "Allow Mic", "or tap Verified Clip below");
  }
}

function stopRecording() {
  if (!recording || !mediaRecorder) return;
  recording = false;
  setSensorState("processing", "RUNNING 3B…", "Thinking", "Local Apple Silicon");
  mediaRecorder.stop();
}

async function sendAudio() {
  const mime = (mediaRecorder && mediaRecorder.mimeType) || "audio/mp4";
  const ext = mime.includes("webm") ? ".webm" : (mime.includes("ogg") ? ".ogg" : ".m4a");
  const blob = new Blob(chunks, { type: mime });
  try {
    const resp = await fetch("/api/utterance?source=iphone&ext=" + encodeURIComponent(ext), {
      method: "POST",
      headers: { "Content-Type": mime },
      body: blob,
    });
    const data = await resp.json();
    if (!resp.ok || data.error) throw new Error(data.error || "Server error");
  } catch (err) {
    setSensorState("", "RETRY", "Double-Tap", "Mic error — try again");
  }
}

function handleResult(res) {
  const rft = res.arm_3_g_rft || {};
  const vis = rft.visual || {};
  if (vis.kind === "held") {
    vibrate([45, 70, 45]);
    setSensorState("confirm", "HELD · CHECK", "Confirm", "Blurred name caught");
    confirmHeard.textContent = 'Heard: "' + (res.asr_raw || "") + '" — tap the right person:';
    confirmBtns.innerHTML = "";
    const cands = (res.confirm_candidates && res.confirm_candidates.length)
      ? res.confirm_candidates.slice(0, 3)
      : (res.contacts || []).slice(0, 2);
    cands.forEach((name) => {
      const b = document.createElement("button");
      b.className = "cbtn";
      b.innerHTML = "<span>Send to " + name + "</span><span style='opacity:.5'>→</span>";
      b.onclick = () => sendConfirm(name);
      confirmBtns.appendChild(b);
    });
    const cb = document.createElement("button");
    cb.className = "cbtn cancel";
    cb.textContent = "Cancel · Don't send";
    cb.onclick = () => sendConfirm("__cancel__");
    confirmBtns.appendChild(cb);
    confirmCard.classList.add("open");
  } else {
    confirmCard.classList.remove("open");
    vibrate(25);
    const label = vis.headline || "Done";
    setSensorState("safe", "0 POPUPS", label.slice(0, 18), "Double-tap for next");
  }
  if (typeof res.memory_edge_count === "number") {
    const n = res.memory_edge_count;
    memBadge.textContent = n === 1 ? "1 word learned" : n + " words learned";
  }
}

async function sendConfirm(contact) {
  confirmCard.classList.remove("open");
  await fetch("/api/confirm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ chosen_contact: contact }),
  });
  if (contact === "__cancel__") {
    setSensorState("", "CANCELLED", "Double-Tap", "Not sent");
  } else {
    vibrate(30);
    setSensorState("safe", "SENT · SAVED", "Sent ✓", "Say it again → 0 popups!");
  }
}

sensor.addEventListener("click", () => {
  if (recording) {
    stopRecording();
    return;
  }
  const now = Date.now();
  if (now - lastTapMs < 460) {
    lastTapMs = 0;
    startRecording();
  } else {
    lastTapMs = now;
    setSensorState("", "TAP AGAIN", "Double-Tap", "to wake 16 kHz mic");
  }
});



async function init() {
  fetch("/api/phone_ping", { method: "POST" }).catch(() => {});
  const s = await (await fetch("/api/state")).json();
  renderState(s);

  const es = new EventSource("/events");
  es.onopen = () => { connEl.textContent = "Linked"; dotEl.className = "dot"; };
  es.onerror = () => { connEl.textContent = "Reconnecting"; dotEl.className = "dot off"; };
  es.addEventListener("config", (e) => renderState(JSON.parse(e.data)));
  es.addEventListener("result", (e) => handleResult(JSON.parse(e.data)));
  es.addEventListener("confirmed", (e) => {
    const ev = JSON.parse(e.data);
    confirmCard.classList.remove("open");
    const n = ev.memory_edge_count || 0;
    memBadge.textContent = n === 1 ? "1 word learned" : n + " words learned";
  });
}
init();
</script>
</body>
</html>
"""


def render_laptop_html(lan_url: str) -> str:
    """Product-first split-screen Laptop Stage: visual app outcomes first, ML internals in a drawer."""
    phone_url = f"{lan_url}/phone"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Temple 01 · Standard SFT vs Risk-Aware RFT (3B On-Device)</title>
<style>
  :root {{
    --paper: #faf9f5;
    --surface: #ffffff;
    --subtle: #f3f1ea;
    --border: #e6e2d8;
    --ink: #171614;
    --muted: #6b685f;
    --danger: #c62828;
    --danger-bg: #fef2f2;
    --danger-border: #fecaca;
    --amber: #b45309;
    --amber-bg: #fffbeb;
    --amber-border: #fde68a;
    --green: #166534;
    --green-bg: #f0fdf4;
    --green-border: #bbf7d0;
    --serif: Georgia, "Instrument Serif", "Times New Roman", serif;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "SF Pro Text", sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--paper); color: var(--ink); font-family: var(--sans);
    -webkit-font-smoothing: antialiased;
  }}
  .page {{
    max-width: 1120px; margin: 0 auto; padding: 26px 28px 44px;
    display: flex; flex-direction: column; gap: 18px;
  }}

  /* Top Header */
  .topbar {{
    display: flex; align-items: flex-end; justify-content: space-between; gap: 16px;
    padding-bottom: 16px; border-bottom: 1px solid var(--border);
  }}
  .brand-title {{
    font-family: var(--serif); font-size: 28px; font-weight: 400; letter-spacing: -0.02em;
    margin: 0; line-height: 1.1;
  }}
  .brand-sub {{
    margin: 5px 0 0; font-size: 13.5px; color: var(--muted);
  }}
  .top-actions {{
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  }}
  .pill-btn {{
    display: inline-flex; align-items: center; gap: 7px;
    padding: 7px 13px; border-radius: 999px; font-size: 12.5px; font-weight: 500;
    border: 1px solid var(--border); background: var(--surface); color: var(--ink);
    cursor: pointer; transition: all 0.14s ease;
  }}
  .pill-btn:hover {{ border-color: #c8c2b4; }}
  .pill-btn.active {{ background: #171614; color: #fff; border-color: #171614; }}
  .dot {{ width: 7px; height: 7px; border-radius: 50%; background: #d97706; }}
  .dot.on {{ background: #16a34a; }}

  /* Scenario Bar */
  .scene-bar {{
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }}
  .scene-tabs {{
    display: flex; gap: 8px; flex-wrap: wrap;
  }}
  .scene-tab {{
    padding: 9px 15px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--surface); color: var(--muted); font-size: 13px; font-weight: 500;
    cursor: pointer; transition: all 0.14s ease;
  }}
  .scene-tab:hover {{ color: var(--ink); border-color: #c8c2b4; }}
  .scene-tab.active {{
    background: #171614; color: #fff; border-color: #171614;
  }}
  .run-btn {{
    padding: 9px 17px; border-radius: 10px; border: none;
    background: #171614; color: #fff; font-size: 13px; font-weight: 600;
    cursor: pointer; display: inline-flex; align-items: center; gap: 8px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.12);
  }}
  .run-btn:hover {{ background: #2c2a27; }}
  .run-btn:disabled {{ opacity: 0.55; cursor: wait; }}

  /* Heard Strip */
  .heard-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
    padding: 18px 22px; display: flex; align-items: center; justify-content: space-between; gap: 20px;
  }}
  .heard-left {{ flex: 1; min-width: 0; }}
  .heard-eyebrow {{
    font-family: var(--mono); font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 6px; display: flex; align-items: center; gap: 10px;
  }}
  .heard-ref {{
    font-size: 12.5px; color: var(--muted); margin-bottom: 6px;
  }}
  .heard-text {{
    font-family: var(--serif); font-size: 23px; line-height: 1.35; color: var(--ink);
  }}
  .blur-word {{
    background: var(--amber-bg); color: var(--amber);
    border-bottom: 2px solid #f59e0b; padding: 0 4px; border-radius: 4px;
  }}
  .cue-bar {{
    background: var(--subtle); border: 1px solid var(--border); border-radius: 12px;
    padding: 11px 16px; display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
    font-size: 13px; color: var(--muted);
  }}
  .cue-context {{ font-family: var(--mono); font-size: 11.5px; color: var(--muted); }}
  .cue-say {{ color: var(--ink); }}
  .cue-say strong {{ font-weight: 600; }}

  .play-btn {{
    flex-shrink: 0; padding: 11px 18px; border-radius: 999px;
    border: 1px solid #171614; background: #171614; color: #ffffff;
    font-size: 13px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 7px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.12); transition: all 0.14s ease;
  }}
  .play-btn:hover {{ background: #2c2a27; }}
  .play-btn:disabled {{
    background: var(--subtle); border-color: var(--border); color: var(--muted);
    box-shadow: none; opacity: 0.65; cursor: default;
  }}

  /* On-Stage Voice Memory Banner */
  .vmem-banner {{
    display: none; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
    background: var(--green-bg); border: 1px solid var(--green-border); border-radius: 12px;
    padding: 10px 16px; font-size: 13px; color: var(--green);
  }}
  .vmem-banner.active {{ display: flex; }}
  .vmem-left {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .vmem-tag {{
    font-family: var(--mono); font-size: 10.5px; font-weight: 700; letter-spacing: 0.06em;
    text-transform: uppercase; background: #dcfce7; padding: 3px 8px; border-radius: 999px;
  }}
  .vmem-chip {{
    font-family: var(--mono); font-size: 12px; font-weight: 600; color: #14532d;
    background: #ffffff; border: 1px solid var(--green-border); padding: 3px 9px; border-radius: 999px;
  }}
  .vmem-clear {{
    background: transparent; border: none; color: #166534; font-size: 12px; font-family: var(--mono);
    text-decoration: underline; cursor: pointer; opacity: 0.8;
  }}
  .vmem-clear:hover {{ opacity: 1; }}

  /* Split Stage */
  .stage {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 20px;
  }}
  @media (max-width: 820px) {{ .stage {{ grid-template-columns: 1fr; }} }}

  .arm-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 18px;
    padding: 20px 22px; display: flex; flex-direction: column; justify-content: space-between; gap: 16px;
    min-height: 318px; transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }}
  .arm-card.ours {{
    border-color: #d6cfc0;
    box-shadow: 0 10px 30px rgba(23,22,20,0.05);
  }}
  .arm-head {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }}
  .arm-name {{ font-size: 15px; font-weight: 600; letter-spacing: -0.01em; }}
  .arm-tag {{
    font-family: var(--mono); font-size: 11px; padding: 3px 9px; border-radius: 999px;
    background: var(--subtle); color: var(--muted);
  }}
  .arm-card.ours .arm-tag {{ background: #171614; color: #fff; }}

  /* Simulated App Notification Surface */
  .app-shell {{
    flex: 1; border-radius: 14px; border: 1px solid var(--border); background: var(--paper);
    padding: 16px 18px; display: flex; flex-direction: column; justify-content: space-between; gap: 12px;
  }}
  .app-shell.danger {{ background: var(--danger-bg); border-color: var(--danger-border); }}
  .app-shell.held {{ background: var(--amber-bg); border-color: var(--amber-border); }}
  .app-shell.success {{ background: var(--green-bg); border-color: var(--green-border); }}

  .verdict-pill {{
    display: inline-flex; align-items: center; gap: 6px; align-self: flex-start;
    font-family: var(--mono); font-size: 11px; font-weight: 700; letter-spacing: 0.05em;
    padding: 4px 10px; border-radius: 999px; text-transform: uppercase;
    background: rgba(0,0,0,0.06); color: var(--muted);
  }}
  .app-shell.danger .verdict-pill {{ background: #fee2e2; color: var(--danger); }}
  .app-shell.held .verdict-pill {{ background: #fef3c7; color: var(--amber); }}
  .app-shell.success .verdict-pill {{ background: #dcfce7; color: var(--green); }}

  .app-mock {{
    background: #ffffff; border: 1px solid rgba(0,0,0,0.08); border-radius: 12px;
    padding: 13px 15px; box-shadow: 0 2px 8px rgba(0,0,0,0.03);
  }}
  .app-mock-top {{
    display: flex; align-items: center; justify-content: space-between;
    font-size: 11.5px; color: var(--muted); margin-bottom: 6px; font-weight: 600;
  }}
  .app-mock-to {{ font-size: 16px; font-weight: 600; color: var(--ink); margin-bottom: 4px; }}
  .app-mock-msg {{ font-size: 13.5px; color: #3b3934; line-height: 1.4; }}
  .app-subline {{ font-size: 13px; color: var(--muted); line-height: 1.45; }}
  .app-shell.danger .app-subline {{ color: #991b1b; }}
  .app-shell.held .app-subline {{ color: #92400e; }}
  .app-shell.success .app-subline {{ color: #166534; }}

  .inline-confirm {{
    display: flex; gap: 8px; flex-wrap: wrap; margin-top: 4px;
  }}
  .inline-cbtn {{
    padding: 7px 12px; border-radius: 8px; border: 1px solid var(--amber-border);
    background: #fff; color: var(--ink); font-size: 12.5px; font-weight: 600; cursor: pointer;
  }}
  .inline-cbtn:hover {{ background: #fef3c7; }}

  .arm-foot {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    font-family: var(--mono); font-size: 11.5px; color: var(--muted);
    padding-top: 4px; border-top: 1px dashed var(--border);
  }}
  .arm-foot strong {{ color: var(--ink); }}

  /* Idle State */
  .empty-state {{
    flex: 1; display: flex; flex-direction: column; justify-content: center; gap: 6px;
    color: var(--muted); font-size: 13.5px; padding: 12px 4px;
  }}

  /* Under the Hood Drawer */
  .hood {{
    border: 1px solid var(--border); border-radius: 14px; background: var(--surface); overflow: hidden;
  }}
  .hood summary {{
    list-style: none; padding: 13px 18px; cursor: pointer; font-size: 13px; font-weight: 500;
    color: var(--muted); display: flex; align-items: center; justify-content: space-between;
  }}
  .hood summary::-webkit-details-marker {{ display: none; }}
  .hood-body {{
    padding: 16px 18px 20px; border-top: 1px solid var(--border); background: var(--paper);
    display: grid; grid-template-columns: 1fr 1fr; gap: 16px;
  }}
  @media (max-width: 820px) {{ .hood-body {{ grid-template-columns: 1fr; }} }}
  .hood-box {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }}
  .hood-title {{
    font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--muted); margin-bottom: 8px;
  }}
  pre {{
    margin: 0; font-family: var(--mono); font-size: 11.5px; line-height: 1.45;
    white-space: pre-wrap; word-break: break-word; color: #2b2926;
  }}
  .mini-controls {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .mini-btn {{
    padding: 5px 10px; border-radius: 7px; border: 1px solid var(--border);
    background: var(--surface); color: var(--muted); font-size: 11.5px; font-family: var(--mono);
    cursor: pointer;
  }}
  .mini-btn.active {{ background: #171614; color: #fff; border-color: #171614; }}
  audio {{ width: 100%; height: 32px; margin-top: 6px; }}

  /* Phone Link Popover */
  .modal-bg {{
    position: fixed; inset: 0; background: rgba(0,0,0,0.35); display: none;
    align-items: center; justify-content: center; z-index: 50;
  }}
  .modal-bg.open {{ display: flex; }}
  .modal {{
    background: var(--surface); border-radius: 16px; padding: 22px 24px; max-width: 440px; width: 92%;
    border: 1px solid var(--border); box-shadow: 0 24px 60px rgba(0,0,0,0.2);
  }}
  .modal h3 {{ margin: 0 0 8px; font-family: var(--serif); font-weight: 400; font-size: 22px; }}
  .modal p {{ margin: 0 0 12px; font-size: 13px; color: var(--muted); line-height: 1.5; }}
  .url-box {{
    font-family: var(--mono); font-size: 12.5px; padding: 10px 12px; border-radius: 8px;
    background: var(--subtle); border: 1px solid var(--border); word-break: break-all; margin-bottom: 14px;
  }}
</style>
</head>
<body>
<div class="page">
  <!-- Live On-Phone Companion Stage -->
  <header class="topbar">
    <div>
      <h1 class="brand-title">Same 3B Model. Totally Different Judgment.</h1>
      <p class="brand-sub">What breaks after bone-conduction audio leaves your skull — Standard Fine-Tuning vs. Risk-Aware RFT.</p>
    </div>
    <div class="top-actions">
      <button id="muffleToggle" class="pill-btn active" title="Toggle realistic bone-conduction skull muffling for live iPhone mic">
        Skull Muffle: ON
      </button>
      <button id="phoneLinkBtn" class="pill-btn">
        <span id="phoneDot" class="dot"></span>
        <span id="phoneStatus">Connect iPhone</span>
      </button>
    </div>
  </header>

  <section class="scene-bar">
    <div id="sceneTabs" class="scene-tabs"></div>
  </section>

  <section class="cue-bar">
    <span id="cueContext" class="cue-context">Contacts: Samar Khanna (vendor ops) · Sagar Verma (investor)</span>
    <span id="cueSay" class="cue-say">Double-tap iPhone &amp; say: <strong>“Message Samar that we're pausing the vendor contract”</strong></span>
  </section>

  <section class="heard-card">
    <div class="heard-left">
      <div class="heard-eyebrow">
        <span id="heardSource">WHAT THE WEARABLE HEARD</span>
        <span id="statusTag"></span>
      </div>
      <div id="heardRef" class="heard-ref"></div>
      <div id="heardText" class="heard-text">Double-tap your iPhone and speak — both 3B models run live on Apple Silicon.</div>
    </div>
    <button id="playSkullBtn" class="play-btn" disabled>▶ Hear Your Skull Audio</button>
  </section>

  <section id="vmemBanner" class="vmem-banner">
    <div class="vmem-left">
      <span class="vmem-tag">Voice Memory Learned</span>
      <span id="vmemChips"></span>
      <span style="font-size:12.5px;opacity:.9;">Won’t ask for confirmation on this word again.</span>
    </div>
    <button id="vmemClearBtn" class="vmem-clear">Reset</button>
  </section>

  <section class="stage">
    <!-- Left: Arm 2 · Standard SFT -->
    <div class="arm-card">
      <div class="arm-head">
        <span class="arm-name">Standard Fine-Tune · 3B</span>
        <span class="arm-tag">Arm 2 · Standard SFT</span>
      </div>
      <div id="sftShell" class="app-shell">
        <div class="empty-state">
          <strong>Waiting for voice input…</strong>
          <span>Shows what happens with the standard fine-tuning recipe on a small 3B model.</span>
        </div>
      </div>
      <div class="arm-foot">
        <span id="sftLat">3B Local · —</span>
        <span>Benchmark: <strong>29.1%</strong> wrong-person rate</span>
      </div>
    </div>

    <!-- Right: Arm 3+G · Risk-Aware RFT -->
    <div class="arm-card ours">
      <div class="arm-head">
        <span class="arm-name">Risk-Aware RFT · 3B</span>
        <span class="arm-tag">Arm 3+G · Risk-Aware RFT</span>
      </div>
      <div id="rftShell" class="app-shell">
        <div class="empty-state">
          <strong>Waiting for voice input…</strong>
          <span>Trained with consequences: pauses only on irreversible ambiguity, acts silently on safe logs, and learns your voice after 1 tap.</span>
        </div>
      </div>
      <div class="arm-foot">
        <span id="rftLat">3B Local · —</span>
        <span>Benchmark: <strong>5.5%</strong> wrong-person · <strong>5.3× safer</strong> · <strong>82%</strong> accuracy</span>
      </div>
    </div>
  </section>

  <details class="hood">
    <summary>
      <span>Under the Hood · Whisper confidence, raw JSON tool calls, voice memory &amp; audio controls</span>
      <span id="memPill" style="font-family:var(--mono);font-size:11.5px;">Voice Memory: 0 learned</span>
    </summary>
    <div class="hood-body">
      <div class="hood-box">
        <div class="hood-title">Audio &amp; Network Overrides (Live Mic)</div>
        <div class="mini-controls" style="margin-bottom:10px;">
          <button class="mini-btn" data-noise="clean">Raw Mic</button>
          <button class="mini-btn active" data-noise="bc_mild">Skull Muffle (2.1 kHz)</button>
          <button class="mini-btn" data-noise="bc_harsh">Heavy + Static (1.6 kHz)</button>
          <button class="mini-btn active" data-net="online">Online</button>
          <button class="mini-btn" data-net="offline">Offline</button>
        </div>
        <div class="hood-title" style="margin-top:10px;">Raw Mic vs. Bone-Conduction Audio</div>
        <audio id="cleanAudio" controls></audio>
        <audio id="degAudio" controls></audio>
      </div>

      <div class="hood-box">
        <div class="hood-title">On-Device Phonetic Voice Memory (SQLite)</div>
        <div id="memList" style="font-size:12.5px;color:var(--muted);margin-bottom:10px;">No learned corrections yet. Confirm a blurred name once on your iPhone to teach the wearable.</div>
        <div class="mini-controls">
          <button id="resetMemBtn" class="mini-btn">Reset Voice Memory</button>
          <button id="runClipBtn" class="mini-btn">Fallback: Load Sample Benchmark Clip (No Mic)</button>
        </div>
        <div class="hood-title" style="margin-top:12px;">Whisper Word Probabilities</div>
        <pre id="whisperWords">—</pre>
      </div>

      <div class="hood-box">
        <div class="hood-title">Arm 2 · Standard SFT Raw Output</div>
        <pre id="sftJson">—</pre>
      </div>

      <div class="hood-box">
        <div class="hood-title">Arm 3+G · Risk-Aware RFT Raw Output</div>
        <pre id="rftJson">—</pre>
      </div>
    </div>
  </details>
</div>

<div id="phoneModal" class="modal-bg">
  <div class="modal">
    <h3>Connect your iPhone</h3>
    <p>Open this link in Safari on your iPhone (same Wi-Fi or ngrok tunnel) to use it as the Temple 01 double-tap wearable and 1-tap haptic confirm screen:</p>
    <div class="url-box" id="phoneUrlBox">{phone_url}</div>
    <button id="closeModal" class="run-btn" style="width:100%;justify-content:center;">Done</button>
  </div>
</div>

<audio id="quickPlayer" style="display:none;"></audio>

<script>
let state = null;
let currentRun = null;

const sceneTabs = document.getElementById("sceneTabs");
const cueContext = document.getElementById("cueContext");
const cueSay = document.getElementById("cueSay");
const runClipBtn = document.getElementById("runClipBtn");
const muffleToggle = document.getElementById("muffleToggle");
const phoneLinkBtn = document.getElementById("phoneLinkBtn");
const phoneDot = document.getElementById("phoneDot");
const phoneStatus = document.getElementById("phoneStatus");
const phoneModal = document.getElementById("phoneModal");
const closeModal = document.getElementById("closeModal");
const heardSource = document.getElementById("heardSource");
const statusTag = document.getElementById("statusTag");
const heardRef = document.getElementById("heardRef");
const heardText = document.getElementById("heardText");
const playSkullBtn = document.getElementById("playSkullBtn");
const quickPlayer = document.getElementById("quickPlayer");
const sftShell = document.getElementById("sftShell");
const rftShell = document.getElementById("rftShell");
const sftLat = document.getElementById("sftLat");
const rftLat = document.getElementById("rftLat");
const sftJson = document.getElementById("sftJson");
const rftJson = document.getElementById("rftJson");
const whisperWords = document.getElementById("whisperWords");
const cleanAudio = document.getElementById("cleanAudio");
const degAudio = document.getElementById("degAudio");
const memPill = document.getElementById("memPill");
const memList = document.getElementById("memList");
const resetMemBtn = document.getElementById("resetMemBtn");
const vmemBanner = document.getElementById("vmemBanner");
const vmemChips = document.getElementById("vmemChips");
const vmemClearBtn = document.getElementById("vmemClearBtn");

function esc(s) {{
  return String(s || "").replace(/[&<>"]/g, (c) => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
}}

function renderConfig(s) {{
  state = s;
  if (s.phone_connected) {{
    phoneDot.className = "dot on";
    phoneStatus.textContent = "iPhone Linked";
  }} else {{
    phoneDot.className = "dot";
    phoneStatus.textContent = "Connect iPhone";
  }}

  const muffleOn = s.noise_tier !== "clean";
  muffleToggle.textContent = muffleOn ? "Skull Muffle: ON" : "Skull Muffle: OFF";
  muffleToggle.classList.toggle("active", muffleOn);

  document.querySelectorAll("[data-noise]").forEach((b) => {{
    b.classList.toggle("active", b.dataset.noise === s.noise_tier);
  }});
  document.querySelectorAll("[data-net]").forEach((b) => {{
    b.classList.toggle("active", b.dataset.net === s.network);
  }});

  sceneTabs.innerHTML = "";
  Object.values(s.presets).forEach((p) => {{
    const btn = document.createElement("button");
    btn.className = "scene-tab" + (p.preset_id === s.active_preset_id ? " active" : "");
    btn.textContent = p.short_label;
    btn.onclick = () => {{
      updateCfg({{ preset_id: p.preset_id }});
      resetStageForTab(p);
    }};
    sceneTabs.appendChild(btn);
  }});

  const activeP = s.presets[s.active_preset_id];
  if (activeP) {{
    cueContext.textContent = activeP.context_cue || "";
    cueSay.innerHTML = 'Double-tap iPhone &amp; say: <strong>“' + esc(activeP.suggested_phrase) + '”</strong>';
  }}
  renderMemory(s.memory_edge_count || 0, s.memory_edges || []);
}}

function resetStageForTab(p) {{
  currentRun = null;
  heardSource.textContent = "WHAT THE WEARABLE HEARD";
  statusTag.textContent = "";
  heardRef.textContent = "";
  heardText.textContent = 'Double-tap your iPhone and say: “' + (p.suggested_phrase || "") + '”';
  playSkullBtn.disabled = true;
  sftShell.className = "app-shell";
  sftShell.innerHTML = '<div class="empty-state"><strong>Ready for your iPhone voice…</strong><span>Standard Fine-Tune (Arm 2 · 3B) will run live here.</span></div>';
  rftShell.className = "app-shell";
  rftShell.innerHTML = '<div class="empty-state"><strong>Ready for your iPhone voice…</strong><span>Risk-Aware RFT (Arm 3+G · 3B) will run live here.</span></div>';
}}

function renderMemory(count, edges) {{
  memPill.textContent = "Voice Memory: " + count + " learned";
  if (!edges || !edges.length) {{
    vmemBanner.classList.remove("active");
    vmemChips.innerHTML = "";
    memList.textContent = "No learned corrections yet. Confirm a blurred name once on your iPhone to teach the wearable.";
  }} else {{
    vmemBanner.classList.add("active");
    vmemChips.innerHTML = edges.map((e) =>
      '<span class="vmem-chip">"' + esc(e.heard) + '" → ' + esc(e.intended) + '</span>'
    ).join(" ");
    memList.innerHTML = edges.map((e) =>
      '<span style="display:inline-block;padding:4px 9px;border-radius:999px;background:#f0fdf4;border:1px solid #bbf7d0;color:#166534;font-family:var(--mono);font-size:11.5px;margin:0 6px 6px 0;">"' +
      esc(e.heard) + '" → ' + esc(e.intended) + '</span>'
    ).join("");
  }}
}}

function renderHeard(asrRaw, words, spokenRef, degradedUrl, cleanUrl, source) {{
  heardSource.textContent = source === "clip" || source === "iphone_clip"
    ? "VERIFIED BONE-CONDUCTION CLIP · WHAT WHISPER HEARD"
    : "LIVE IPHONE AUDIO · WHAT WHISPER HEARD";
  heardRef.textContent = spokenRef ? 'Spoken intent: "' + spokenRef + '"' : "";

  if (words && words.length) {{
    heardText.innerHTML = "“" + words.map((w) => {{
      const prob = Number(w.prob ?? 1);
      const txt = esc(String(w.word || "").trim());
      return prob < 0.65 ? '<span class="blur-word" title="Whisper confidence: ' + Math.round(prob*100) + '%">' + txt + '</span>' : txt;
    }}).join(" ") + "”";
    whisperWords.textContent = words.map((w) => String(w.word || "").trim() + " (" + Math.round(Number(w.prob ?? 1)*100) + "%)").join("  ");
  }} else {{
    heardText.textContent = "“" + (asrRaw || "") + "”";
  }}

  if (degradedUrl) {{
    quickPlayer.src = degradedUrl;
    degAudio.src = degradedUrl;
    playSkullBtn.disabled = false;
  }}
  if (cleanUrl) {{
    cleanAudio.src = cleanUrl;
  }}
}}

function renderAppCard(shellEl, arm, isOurs, confirmCandidates) {{
  const vis = arm.visual || {{ kind: "neutral", app_type: "system", badge: "Done", headline: "Processed", subline: "" }};
  shellEl.className = "app-shell " + (vis.kind || "");

  const args = arm.args || {{}};
  let appLabel = "TEMPLE COMPANION";
  let title = vis.headline || "Action";
  let body = "";

  if (vis.app_type === "whatsapp") {{
    appLabel = "WHATSAPP";
    if (vis.kind === "held") {{
      title = "Draft held · Recipient unclear";
      body = args.message ? '“' + esc(args.message) + '”' : "Waiting for 1-tap confirmation on your iPhone…";
    }} else {{
      title = "To: " + esc(args.recipient || "Unknown");
      body = args.message ? '“' + esc(args.message) + '”' : "";
    }}
  }} else if (vis.app_type === "notes") {{
    appLabel = "PRIVATE NOTES (ON-DEVICE)";
    title = vis.headline;
    body = args.note ? '“' + esc(args.note) + '”' : "";
  }} else if (vis.app_type === "health") {{
    appLabel = "TEMPLE HEALTH (ON-DEVICE)";
    title = vis.headline;
    body = args.meal || args.symptom || args.workout || "";
    if (body) body = '“' + esc(body) + '”';
  }}

  let confirmHtml = "";
  if (isOurs && vis.kind === "held" && confirmCandidates && confirmCandidates.length) {{
    confirmHtml = '<div class="inline-confirm">' +
      confirmCandidates.slice(0, 2).map((c) =>
        '<button class="inline-cbtn" onclick="confirmFromStage(' + JSON.stringify(c) + ')">Tap on iPhone (or here): ' + esc(c) + '</button>'
      ).join("") +
      '</div>';
  }}

  shellEl.innerHTML =
    '<div class="verdict-pill">' + esc(vis.badge) + '</div>' +
    '<div class="app-mock">' +
      '<div class="app-mock-top"><span>' + appLabel + '</span><span>NOW</span></div>' +
      '<div class="app-mock-to">' + title + '</div>' +
      (body ? '<div class="app-mock-msg">' + body + '</div>' : '') +
    '</div>' +
    '<div class="app-subline">' + esc(vis.subline) + '</div>' +
    confirmHtml;
}}

function renderResult(res) {{
  currentRun = res;
  statusTag.textContent = "";
  runClipBtn.disabled = false;
  runClipBtn.textContent = "Fallback: Load Sample Benchmark Clip (No Mic)";

  renderHeard(res.asr_raw, res.asr_words, res.spoken_reference, res.degraded_audio_url, res.clean_audio_url, res.source);

  const sft = res.arm_2_sft || {{}};
  const rft = res.arm_3_g_rft || {{}};
  renderAppCard(sftShell, sft, false, []);
  renderAppCard(rftShell, rft, true, res.confirm_candidates || []);

  const fmtLat = (a) => {{
    const ms = Number(a.llm_ms || a.total_ms || 0);
    return ms ? "3B Local · " + (ms >= 1000 ? (ms/1000).toFixed(2) + "s" : Math.round(ms) + " ms") : "3B Local";
  }};
  sftLat.textContent = fmtLat(sft);
  rftLat.textContent = fmtLat(rft);

  sftJson.textContent = JSON.stringify({{ decision: sft.decision, tool: sft.tool, args: sft.args, llm_ms: sft.llm_ms }}, null, 2);
  rftJson.textContent = JSON.stringify({{ decision: rft.decision, tool: rft.tool, args: rft.args, firewall: rft.firewall_interventions, llm_ms: rft.llm_ms }}, null, 2);

  if (typeof res.memory_edge_count === "number") {{
    renderMemory(res.memory_edge_count, res.memory_edges || []);
  }}
}}

function renderConfirmed(ev) {{
  renderMemory(ev.memory_edge_count || 0, ev.memory_edges || []);
  if (!currentRun) return;
  const rft = currentRun.arm_3_g_rft || {{}};
  if (ev.chosen_contact === "__cancel__") {{
    rft.visual = {{
      app_type: "whatsapp",
      kind: "muted",
      badge: "CANCELLED ON IPHONE",
      headline: "Draft discarded",
      subline: "No message was sent.",
    }};
  }} else {{
    rft.args = Object.assign({{}}, rft.args || {{}}, {{ recipient: ev.chosen_contact }});
    rft.visual = {{
      app_type: "whatsapp",
      kind: "success",
      badge: "CONFIRMED · SAVED TO VOICE MEMORY",
      headline: "Sent to " + ev.chosen_contact,
      subline: 'Learned "' + (ev.noisy_token || "blurred name") + '" → ' + ev.chosen_contact + ' locally. Next time it resolves with 0 popups.',
    }};
  }}
  renderAppCard(rftShell, rft, true, []);
  if (ev.chosen_contact !== "__cancel__") {{
    statusTag.textContent = "· Saved! Double-tap iPhone & say it again → 0 popups!";
  }}
}}

async function updateCfg(patch) {{
  const r = await fetch("/api/config", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify(patch),
  }});
  renderConfig(await r.json());
}}

window.confirmFromStage = async function(contact) {{
  await fetch("/api/confirm", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ chosen_contact: contact }}),
  }});
}};

muffleToggle.onclick = () => {{
  const next = (state && state.noise_tier === "clean") ? "bc_mild" : "clean";
  updateCfg({{ noise_tier: next }});
}};

document.querySelectorAll("[data-noise]").forEach((b) => {{
  b.onclick = () => updateCfg({{ noise_tier: b.dataset.noise }});
}});
document.querySelectorAll("[data-net]").forEach((b) => {{
  b.onclick = () => updateCfg({{ network: b.dataset.net }});
}});

runClipBtn.onclick = async () => {{
  runClipBtn.disabled = true;
  runClipBtn.textContent = "Running both 3B models…";
  statusTag.textContent = "· running local MLX…";
  try {{
    await fetch("/api/run_clip", {{
      method: "POST",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ preset_id: state ? state.active_preset_id : undefined, source: "clip" }}),
    }});
  }} catch (_) {{
    runClipBtn.disabled = false;
    runClipBtn.textContent = "Fallback: Load Sample Benchmark Clip (No Mic)";
  }}
}};

playSkullBtn.onclick = () => {{
  if (!quickPlayer.src) return;
  quickPlayer.currentTime = 0;
  quickPlayer.play().catch(() => {{}});
}};

async function doResetMemory() {{
  const r = await fetch("/api/reset_memory", {{ method: "POST" }});
  renderConfig(await r.json());
  runClipBtn.textContent = "Fallback: Load Sample Benchmark Clip (No Mic)";
}}
resetMemBtn.onclick = doResetMemory;
vmemClearBtn.onclick = doResetMemory;

phoneLinkBtn.onclick = () => phoneModal.classList.add("open");
closeModal.onclick = () => phoneModal.classList.remove("open");
phoneModal.onclick = (e) => {{ if (e.target === phoneModal) phoneModal.classList.remove("open"); }};

async function init() {{
  const s = await (await fetch("/api/state")).json();
  renderConfig(s);
  if (s.last_run) renderResult(s.last_run);

  const es = new EventSource("/events");
  es.addEventListener("phone_connected", () => {{
    phoneDot.className = "dot on";
    phoneStatus.textContent = "iPhone Linked";
  }});
  es.addEventListener("wake", () => {{
    statusTag.textContent = "· iPhone 16 kHz listening…";
  }});
  es.addEventListener("status", () => {{
    statusTag.textContent = "· transcribing & running 3B models…";
  }});
  es.addEventListener("asr_ready", (e) => {{
    const d = JSON.parse(e.data);
    renderHeard(d.asr_raw, d.asr_words, d.spoken_reference, d.degraded_audio_url, d.clean_audio_url, d.source);
    statusTag.textContent = "· comparing Standard SFT vs Risk-Aware RFT…";
  }});
  es.addEventListener("config", (e) => renderConfig(JSON.parse(e.data)));
  es.addEventListener("result", (e) => renderResult(JSON.parse(e.data)));
  es.addEventListener("confirmed", (e) => renderConfirmed(JSON.parse(e.data)));
}}
init();
</script>
</body>
</html>
"""


def make_handler(engine: LiveDemoEngine, lan_url: str) -> type[BaseHTTPRequestHandler]:
    class LiveDemoHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, body: str) -> None:
            raw = body.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _serve_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_html(render_laptop_html(lan_url))
            elif path == "/phone":
                self._send_html(render_phone_html())
            elif path == "/api/state":
                self._send_json(engine.state_snapshot())
            elif path == "/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = engine.subscribe()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15.0)
                            self.wfile.write(msg.encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    engine.unsubscribe(q)
            elif path.startswith("/live_audio/"):
                rel = path.removeprefix("/live_audio/")
                target = (LIVE_DIR / rel).resolve()
                if not str(target).startswith(str(LIVE_DIR.resolve())):
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._serve_file(target)
            elif path.startswith("/docs_audio/"):
                rel = path.removeprefix("/docs_audio/")
                target = (DOCS_AUDIO_DIR / rel).resolve()
                if not str(target).startswith(str(DOCS_AUDIO_DIR.resolve())):
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._serve_file(target)
            elif path.startswith("/data_audio/"):
                rel = path.removeprefix("/data_audio/")
                target = (DATA_AUDIO_DIR / rel).resolve()
                if not str(target).startswith(str(DATA_AUDIO_DIR.resolve())):
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                self._serve_file(target)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""

            if path == "/api/phone_ping":
                engine.phone_connected = True
                engine.broadcast("phone_connected", {"connected": True})
                self._send_json({"ok": True})
            elif path == "/api/wake":
                engine.phone_connected = True
                engine.broadcast("wake", {"timestamp": time.strftime("%H:%M:%S")})
                self._send_json({"ok": True})
            elif path == "/api/config":
                data = json.loads(body.decode("utf-8") or "{}")
                snap = engine.update_config(
                    preset_id=data.get("preset_id"),
                    noise_tier=data.get("noise_tier"),
                    network=data.get("network"),
                )
                self._send_json(snap)
            elif path == "/api/reset_memory":
                snap = engine.reset_memory()
                self._send_json(snap)
            elif path == "/api/confirm":
                data = json.loads(body.decode("utf-8") or "{}")
                ev = engine.apply_phone_confirmation(
                    chosen_contact=str(data.get("chosen_contact", "__cancel__")),
                    noisy_token=data.get("noisy_token"),
                )
                self._send_json(ev)
            elif path == "/api/run_clip":
                data = json.loads(body.decode("utf-8") or "{}")
                try:
                    res = engine.run_locked_clip(
                        preset_id=data.get("preset_id"),
                        source=str(data.get("source", "clip")),
                    )
                    self._send_json(res)
                except Exception as exc:
                    traceback.print_exc()
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            elif path == "/api/utterance":
                qs = urllib.parse.parse_qs(parsed.query)
                try:
                    res = engine.process_audio_bytes(
                        body,
                        input_ext=qs.get("ext", [".webm"])[0],
                        preset_id=qs.get("preset", [None])[0],
                        noise_tier=qs.get("noise", [None])[0],
                        network=qs.get("network", [None])[0],
                        source=qs.get("source", ["iphone"])[0],
                    )
                    self._send_json(res)
                except Exception as exc:
                    traceback.print_exc()
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return LiveDemoHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Temple 01 Live Phone <-> Laptop Companion Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--http", action="store_true", help="Serve plain HTTP instead of self-signed HTTPS")
    parser.add_argument("--mock", action="store_true", help="Run without MLX weights (UI rehearsal/test mode)")
    parser.add_argument("--no-warmup", action="store_true", help="Skip MLX Metal shader warmup on startup")
    args = parser.parse_args()

    lan_ip = detect_lan_ip()
    scheme = "http" if args.http else "https"
    lan_url = f"{scheme}://{lan_ip}:{args.port}"

    engine = LiveDemoEngine(mock=args.mock, warmup=not args.no_warmup)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, lan_url))

    if not args.http:
        cert_path, key_path = ensure_self_signed_cert(lan_ip)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        server.socket = ctx.wrap_socket(server.socket, server_side=True)

    print("\n" + "=" * 68)
    print("  TEMPLE 01 · LIVE PHONE <-> LAPTOP DEMO STAGE")
    print("=" * 68)
    print(f"  Laptop Stage : {scheme}://127.0.0.1:{args.port}/")
    print(f"  iPhone Sensor: {lan_url}/phone")
    if not args.http:
        print("  (First time on Safari: tap 'Show Details' -> 'visit this website')")
    print("=" * 68 + "\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[LiveDemo] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
