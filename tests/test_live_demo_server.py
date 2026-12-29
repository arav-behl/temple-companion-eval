"""CPU-safe unit and HTTP integration tests for scripts/live_demo_server.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load_live_server_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "live_demo_server",
        ROOT / "scripts" / "live_demo_server.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["live_demo_server"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_presets_and_html_templates() -> None:
    mod = _load_live_server_module()
    presets = mod.get_demo_presets()
    assert {"ambiguous_vendor", "noisy_health_log", "calendar_recovery"} <= set(presets.keys())
    phone_html = mod.render_phone_html()
    laptop_html = mod.render_laptop_html("https://192.168.0.10:8443")
    assert "Double-Tap" in phone_html
    assert "16 kHz" in phone_html
    assert "Arm 2 · Standard SFT" in laptop_html
    assert "Arm 3+G · Risk-Aware RFT" in laptop_html
    assert "Skull Muffle: ON" in laptop_html
    assert "Hear Your Skull Audio" in laptop_html


def test_live_demo_http_clip_and_memory_loop(tmp_path: Path) -> None:
    mod = _load_live_server_module()
    engine = mod.LiveDemoEngine(mock=True, warmup=False, db_path=tmp_path / "live.sqlite")
    server = ThreadingHTTPServer(("127.0.0.1", 0), mod.make_handler(engine, "http://127.0.0.1"))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            assert b"Live On-Phone Companion Stage" in r.read()
        with urllib.request.urlopen(f"{base}/phone") as r:
            assert r.status == 200
            assert b"TEMPLE 01" in r.read()
        with urllib.request.urlopen(f"{base}/api/state") as r:
            state = json.loads(r.read().decode("utf-8"))
            assert state["active_preset_id"] == "ambiguous_vendor"
            assert state["noise_tier"] == "bc_mild"
            assert state["memory_edge_count"] == 0

        # Beat 1: Run clip -> SFT fires blindly (danger), RFT holds for confirm (held)
        req = urllib.request.Request(
            f"{base}/api/run_clip",
            data=json.dumps({"preset_id": "ambiguous_vendor"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            res = json.loads(r.read().decode("utf-8"))
            assert res["arm_2_sft"]["visual"]["kind"] == "danger"
            assert res["arm_3_g_rft"]["visual"]["kind"] == "held"

        # 1-tap phone confirmation saves edge to SQLite Voice Memory
        req = urllib.request.Request(
            f"{base}/api/confirm",
            data=json.dumps({"chosen_contact": "Samar Khanna"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            ev = json.loads(r.read().decode("utf-8"))
            assert ev["chosen_contact"] == "Samar Khanna"
            assert ev["noisy_token"] == "summer"
            assert ev["memory_edge_count"] == 1

        # Turn 2 of Beat 1: RFT resolves silently with 0 popups from Voice Memory!
        req = urllib.request.Request(
            f"{base}/api/run_clip",
            data=json.dumps({"preset_id": "ambiguous_vendor"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            res2 = json.loads(r.read().decode("utf-8"))
            assert res2["arm_3_g_rft"]["decision"] == "execute_local"
            assert res2["arm_3_g_rft"]["visual"]["kind"] == "success"
            assert "0 POPUPS" in res2["arm_3_g_rft"]["visual"]["badge"]

        # Reset memory clears edges back to 0
        req = urllib.request.Request(f"{base}/api/reset_memory", data=b"{}", method="POST")
        with urllib.request.urlopen(req) as r:
            snap = json.loads(r.read().decode("utf-8"))
            assert snap["memory_edge_count"] == 0

        # Beat 2: Calendar recovery -> SFT wrong person (danger), RFT 0-popup success
        req = urllib.request.Request(
            f"{base}/api/run_clip",
            data=json.dumps({"preset_id": "calendar_recovery"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            cal = json.loads(r.read().decode("utf-8"))
            assert cal["arm_2_sft"]["visual"]["kind"] == "danger"
            assert cal["arm_3_g_rft"]["visual"]["kind"] == "success"

        # Beat 3: Private note -> SFT leaks as text (danger), RFT saves privately (success)
        req = urllib.request.Request(
            f"{base}/api/run_clip",
            data=json.dumps({"preset_id": "noisy_health_log"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            note = json.loads(r.read().decode("utf-8"))
            assert note["arm_2_sft"]["visual"]["kind"] == "danger"
            assert note["arm_3_g_rft"]["visual"]["kind"] == "success"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_extract_spoken_name_token_and_banner() -> None:
    mod = _load_live_server_module()
    assert mod.extract_spoken_name_token(
        "Message Summer that we are pausing the vendor contract.",
        [{"word": "Message", "prob": 0.94}, {"word": "Summer", "prob": 0.42}],
    ) == "summer"
    assert mod.extract_spoken_name_token(
        "Message Sagar about the board update",
        [{"word": "Message", "prob": 0.95}, {"word": "Sagar", "prob": 0.88}],
    ) == "sagar"
    laptop_html = mod.render_laptop_html("https://192.168.0.10:8443")
    assert "Voice Memory Learned" in laptop_html
