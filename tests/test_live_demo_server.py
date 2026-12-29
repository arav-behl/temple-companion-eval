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


def test_live_demo_http_and_confirm_flow(tmp_path: Path) -> None:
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
            assert state["memory_edge_count"] == 0

        # Switch preset via POST /api/config
        req = urllib.request.Request(
            f"{base}/api/config",
            data=json.dumps({"preset_id": "noisy_health_log", "network": "offline"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            cfg = json.loads(r.read().decode("utf-8"))
            assert cfg["active_preset_id"] == "noisy_health_log"
            assert cfg["network"] == "offline"

        # Process mock utterance on ambiguous_vendor
        req = urllib.request.Request(
            f"{base}/api/utterance?preset=ambiguous_vendor&noise=bc_harsh&network=online",
            data=b"mock-audio",
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            res = json.loads(r.read().decode("utf-8"))
            assert res["arm_2_sft"]["decision"] == "execute_local"
            assert res["arm_3_g_rft"]["decision"] == "confirm_before_execute"

        # 1-tap phone confirmation should persist an edge in SQLite Mistake-Memory Graph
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
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
