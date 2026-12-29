"""Tests verifying the generated interactive Audio A/B Explorer and audio assets."""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
HTML_PATH = DOCS_DIR / "index.html"
AUDIO_DIR = DOCS_DIR / "audio"


def test_explorer_html_exists_and_has_locked_metrics() -> None:
    assert HTML_PATH.exists(), "docs/index.html should exist for GitHub Pages demo"
    html = HTML_PATH.read_text(encoding="utf-8")
    assert "Temple 01" in html
    # Headline locked numbers from test_locked_results.json
    assert "0.522" in html
    assert "0.488" in html
    assert "test_locked_049" in html
    assert "test_locked_064" in html
    assert "test_locked_024" in html
    assert "test_locked_046" in html


def test_explorer_referenced_audio_clips_exist() -> None:
    html = HTML_PATH.read_text(encoding="utf-8")
    refs = set(re.findall(r"audio/[A-Za-z0-9_\-]+\.mp3", html))
    assert len(refs) >= 24, f"Expected >=24 clean+degraded audio refs, found {len(refs)}"
    for rel in sorted(refs):
        audio_file = DOCS_DIR / rel
        assert audio_file.exists(), f"Missing audio asset referenced by explorer: {rel}"
        assert audio_file.stat().st_size > 1024, f"Audio file too small: {rel}"


def test_audio_dir_has_paired_clean_and_degraded_clips() -> None:
    mp3s = sorted(p.name for p in AUDIO_DIR.glob("*.mp3"))
    assert len(mp3s) >= 36
    clean = {name.replace("_clean.mp3", "") for name in mp3s if name.endswith("_clean.mp3")}
    degraded = {
        name.replace("_degraded.mp3", "") for name in mp3s if name.endswith("_degraded.mp3")
    }
    assert clean == degraded, "Every exported demo clip should have both clean and degraded audio"
