"""The shipped example config and service template stay valid and free of machine details."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from framescribe.config import Settings, load_settings

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "config.example.toml"
UNIT = ROOT / "systemd" / "user" / "framescribe-watch.service"


def test_example_config_loads_and_matches_defaults() -> None:
    loaded = load_settings(EXAMPLE)
    defaults = Settings()
    assert loaded.model_dump() == defaults.model_dump()


def test_example_config_documents_every_setting() -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    expected_top = {
        n for n, f in Settings.model_fields.items() if not hasattr(f.annotation, "model_fields")
    }
    commented = set(re.findall(r"^#\s*([a-z_]+)\s*=", text, re.MULTILINE))
    for key in expected_top:
        assert key in raw or key in commented, f"top-level key {key} is not documented"
    for name, field in Settings.model_fields.items():
        sub = getattr(field.annotation, "model_fields", None)
        if sub is None:
            continue
        assert f"[{name}]" in text, f"section [{name}] missing"
        for key in sub:
            assert key in raw.get(name, {}) or re.search(rf"^#\s*{key}\s*=", text, re.MULTILINE), (
                f"{name}.{key} is not documented"
            )


def test_service_unit_is_generic() -> None:
    text = UNIT.read_text(encoding="utf-8")
    assert "EnvironmentFile=-%h/.config/framescribe/env" in text
    assert re.search(r"^ExecStart=%h/", text, re.MULTILINE)
    assert re.search(r"^Nice=\d+", text, re.MULTILINE)
    assert "WantedBy=default.target" in text
    assert not re.search(r"/home/|/Us" r"ers/|/run/media", text)
