from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from framescribe.cli import app
from framescribe.config import (
    ConfigError,
    Settings,
    default_config_path,
    default_ledger_path,
    load_settings,
)


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_are_local_and_neutral(tmp_path: Path) -> None:
    s = load_settings()
    assert s.llm.provider == "ollama"
    assert s.llm.model == "llama3.2:3b"
    assert s.whisper.device == "cpu"
    assert s.whisper.compute_type == "int8"
    assert s.vlm.mode == "off"
    assert s.openwebui.enabled is False
    assert s.nice is None


def test_default_paths_follow_xdg(tmp_path: Path) -> None:
    s = load_settings()
    assert s.ledger_path == tmp_path / "xdg-state" / "framescribe" / "ledger.db"
    assert default_config_path() == tmp_path / "xdg-config" / "framescribe" / "config.toml"
    assert default_ledger_path() == s.ledger_path


def test_default_paths_fall_back_to_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("XDG_STATE_HOME")
    monkeypatch.delenv("XDG_CONFIG_HOME")
    s = load_settings()
    assert s.ledger_path == tmp_path / "home" / ".local" / "state" / "framescribe" / "ledger.db"
    assert s.notes_dir == tmp_path / "home" / "framescribe-notes"


def test_toml_overrides_defaults(tmp_path: Path) -> None:
    cfg = write(
        tmp_path / "c.toml",
        'notes_dir = "~/notes-out"\n[whisper]\nmodel = "base"\ncpu_threads = 3\n'
        "[chunking]\nmax_minutes = 8\n",
    )
    s = load_settings(cfg)
    assert s.whisper.model == "base"
    assert s.whisper.cpu_threads == 3
    assert s.chunking.max_minutes == 8
    assert s.notes_dir == tmp_path / "home" / "notes-out"
    assert s.whisper.compute_type == "int8"  # untouched default survives a partial section


def test_env_overrides_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = write(tmp_path / "c.toml", '[whisper]\nmodel = "base"\n[llm]\nprovider = "ollama"\n')
    monkeypatch.setenv("FRAMESCRIBE_WHISPER_MODEL", "tiny")
    monkeypatch.setenv("FRAMESCRIBE_NICE", "10")
    monkeypatch.setenv("FRAMESCRIBE_VLM_MODE", "auto")
    s = load_settings(cfg)
    assert s.whisper.model == "tiny"
    assert s.nice == 10
    assert s.vlm.mode == "auto"


def test_explicit_overrides_beat_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRAMESCRIBE_VLM_MODE", "auto")
    s = load_settings(overrides={"vlm": {"mode": "all"}})
    assert s.vlm.mode == "all"


def test_config_path_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    default = default_config_path()
    default.parent.mkdir(parents=True)
    write(default, '[whisper]\nmodel = "from-default"\n')
    env_cfg = write(tmp_path / "env.toml", '[whisper]\nmodel = "from-env"\n')
    flag_cfg = write(tmp_path / "flag.toml", '[whisper]\nmodel = "from-flag"\n')
    assert load_settings().whisper.model == "from-default"
    monkeypatch.setenv("FRAMESCRIBE_CONFIG", str(env_cfg))
    assert load_settings().whisper.model == "from-env"
    assert load_settings(flag_cfg).whisper.model == "from-flag"


def test_summarizer_aliases_and_specific_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRAMESCRIBE_LLM_PROVIDER", "openai")
    monkeypatch.setenv("FRAMESCRIBE_MODEL", "alias-model")
    monkeypatch.setenv("FRAMESCRIBE_API_KEY", "sk-alias")
    s = load_settings()
    assert s.llm.provider == "openai"
    assert s.llm.model == "alias-model"
    assert s.llm.api_key is not None
    assert s.llm.api_key.get_secret_value() == "sk-alias"
    monkeypatch.setenv("FRAMESCRIBE_LLM_MODEL", "specific-model")
    assert load_settings().llm.model == "specific-model"


def test_list_env_is_comma_split(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRAMESCRIBE_VIDEO_EXTENSIONS", "mp4, .MKV")
    assert load_settings().video_extensions == [".mp4", ".mkv"]


def test_secrets_never_appear_in_repr_or_redacted_dump(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRAMESCRIBE_API_KEY", "sk-very-secret")
    monkeypatch.setenv("FRAMESCRIBE_OPENWEBUI_API_KEY", "owui-secret")
    s = load_settings()
    assert "sk-very-secret" not in repr(s)
    assert "owui-secret" not in repr(s)
    dump = str(s.redacted())
    assert "sk-very-secret" not in dump
    assert "owui-secret" not in dump


def test_cloud_provider_requires_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRAMESCRIBE_LLM_PROVIDER", "anthropic")
    with pytest.raises(ConfigError, match="llm.model is required"):
        load_settings()


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    cfg = write(tmp_path / "c.toml", '[whisper]\nmodle = "typo"\n')
    with pytest.raises(ConfigError, match="whisper.modle"):
        load_settings(cfg)


def test_invalid_value_and_bad_toml_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="frames.scene_threshold"):
        load_settings(write(tmp_path / "a.toml", "[frames]\nscene_threshold = 3\n"))
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_settings(write(tmp_path / "b.toml", "this is = = not toml"))
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "missing.toml")


def test_is_video_uses_configured_extensions() -> None:
    s = Settings()
    assert s.is_video(Path("a/b/LESSON.MP4"))
    assert not s.is_video(Path("notes.txt"))


def test_cli_version_and_config_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FRAMESCRIBE_API_KEY", "sk-hidden")
    runner = CliRunner()
    assert runner.invoke(app, ["version"]).stdout.strip() == "1.0.0"
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "sk-hidden" not in result.stdout
    assert '"provider": "ollama"' in result.stdout
    bad = runner.invoke(app, ["config", "--config", str(tmp_path / "nope.toml")])
    assert bad.exit_code == 2
