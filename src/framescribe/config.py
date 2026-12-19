"""Settings models and the layered loader.

Precedence, lowest to highest: built-in defaults, ``config.toml``, ``FRAMESCRIBE_*``
environment variables, explicit overrides (command-line flags).

Environment variables are named ``FRAMESCRIBE_<KEY>`` for top-level keys and
``FRAMESCRIBE_<SECTION>_<KEY>`` for keys inside a section, for example
``FRAMESCRIBE_WHISPER_MODEL`` or ``FRAMESCRIBE_LLM_PROVIDER``. Two short aliases target the
summarizer: ``FRAMESCRIBE_MODEL`` and ``FRAMESCRIBE_API_KEY``.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, get_origin

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

ENV_PREFIX = "FRAMESCRIBE_"
APP_DIR = "framescribe"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"


class ConfigError(Exception):
    """Raised for unreadable or invalid configuration."""


# --------------------------------------------------------------------------- default paths


def _env_dir(env: Mapping[str, str], var: str, fallback: Path) -> Path:
    value = env.get(var, "").strip()
    return Path(value).expanduser() if value else fallback


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    base = _env_dir(env, "XDG_CONFIG_HOME", Path.home() / ".config")
    return base / APP_DIR / "config.toml"


def default_state_dir(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    base = _env_dir(env, "XDG_STATE_HOME", Path.home() / ".local" / "state")
    return base / APP_DIR


def default_ledger_path(env: Mapping[str, str] | None = None) -> Path:
    return default_state_dir(env) / "ledger.db"


def default_work_dir(env: Mapping[str, str] | None = None) -> Path:
    return default_state_dir(env) / "work"


def default_notes_dir(env: Mapping[str, str] | None = None) -> Path:
    return Path.home() / "framescribe-notes"


# --------------------------------------------------------------------------- models


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class WhisperSettings(_Section):
    backend: Literal["faster-whisper"] = "faster-whisper"
    model: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = Field(0, ge=0, description="0 lets the engine choose")
    language: str | None = None
    beam_size: int = Field(5, ge=1)
    vad_filter: bool = True
    model_dir: Path | None = None


class FramesSettings(_Section):
    scene_threshold: float = Field(0.05, ge=0.0, le=1.0)
    min_interval_s: float = Field(5.0, ge=0.0)
    max_frames: int = Field(80, ge=1)
    fallback_interval_s: float = Field(
        60.0, ge=0.0, description="add a frame after this long without one; 0 disables"
    )
    dedup_hamming: int = Field(
        6, ge=0, le=64, description="max Hamming distance counted as duplicate"
    )
    hash_size: int = Field(8, ge=2, le=16)
    ffmpeg_threads: int = Field(0, ge=0, description="0 lets ffmpeg choose")


class OcrSettings(_Section):
    enabled: bool = True
    min_confidence: float = Field(0.5, ge=0.0, le=1.0)
    min_chars: int = Field(20, ge=0, description="shorter results are not shown as slide blocks")


class VlmSettings(_Section):
    mode: Literal["off", "auto", "all"] = "off"
    model: str = "qwen2.5vl:3b"
    prompt: str = (
        "Describe this video frame for study notes. If it is a diagram or chart, "
        "explain what it shows and transcribe its labels. Be concise."
    )
    auto_max_chars: int = Field(
        40, ge=0, description="auto mode captions frames with less OCR text"
    )
    keep_alive: str = "5m"
    unload_after: bool = True
    timeout_s: float = Field(300.0, gt=0)


class OllamaSettings(_Section):
    host: str = "http://localhost:11434"
    keep_alive: str = "5m"
    num_ctx: int | None = Field(None, ge=256)
    timeout_s: float = Field(600.0, gt=0)
    think: bool | None = Field(
        False, description="False hides reasoning; None leaves it to the model default"
    )

    @field_validator("think", mode="before")
    @classmethod
    def _think_default(cls, value: Any) -> Any:
        """TOML and environment variables have no null: ``"default"`` means None."""
        if isinstance(value, str) and value.strip().lower() in {"default", "none"}:
            return None
        return value


class LlmSettings(_Section):
    provider: Literal["ollama", "openai", "anthropic"] = "ollama"
    model: str | None = None
    base_url: str | None = None
    api_key: SecretStr | None = None
    temperature: float = Field(0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(2048, ge=16)
    timeout_s: float = Field(600.0, gt=0)
    anthropic_version: str = "2023-06-01"

    @model_validator(mode="after")
    def _default_model(self) -> LlmSettings:
        if not self.model:
            if self.provider != "ollama":
                raise ValueError(f"llm.model is required for provider '{self.provider}'")
            object.__setattr__(self, "model", DEFAULT_OLLAMA_MODEL)
        return self


class ChunkingSettings(_Section):
    max_minutes: float = Field(12.0, gt=0)
    max_tokens: int = Field(3500, ge=100)
    chars_per_token: float = Field(4.0, gt=0)


class OpenWebUISettings(_Section):
    enabled: bool = False
    base_url: str = "http://localhost:3000"
    api_key: SecretStr | None = None
    knowledge_id: str | None = None
    timeout_s: float = Field(300.0, gt=0)


class WatchSettings(_Section):
    poll_interval_s: float = Field(5.0, gt=0)
    stable_seconds: float = Field(15.0, ge=0, description="size must stay unchanged this long")
    recursive: bool = True


class OutputSettings(_Section):
    pdf: bool = Field(True, description="render a PDF for every note")
    keep_markdown: bool = Field(False, description="keep the .md once the PDF is verified")
    keep_artifacts: bool = Field(
        False, description="keep slide images, assets folder and metadata.json after the PDF"
    )


class Settings(_Section):
    notes_dir: Path = Field(default_factory=default_notes_dir)
    ledger_path: Path = Field(default_factory=default_ledger_path)
    work_dir: Path = Field(default_factory=default_work_dir)
    nice: int | None = Field(None, ge=0, le=19, description="process niceness; unset keeps default")
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    video_extensions: list[str] = Field(
        default_factory=lambda: [".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"]
    )
    log_level: str = "INFO"

    whisper: WhisperSettings = Field(default_factory=WhisperSettings)
    frames: FramesSettings = Field(default_factory=FramesSettings)
    ocr: OcrSettings = Field(default_factory=OcrSettings)
    vlm: VlmSettings = Field(default_factory=VlmSettings)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    llm: LlmSettings = Field(default_factory=LlmSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    openwebui: OpenWebUISettings = Field(default_factory=OpenWebUISettings)
    watch: WatchSettings = Field(default_factory=WatchSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)

    @property
    def archive_dir(self) -> Path:
        """Private copy of metadata.json and slide images, outside the notes folder.

        Laid out like a notes folder (``assets/<slug>/...``) so ``resummarize`` can work after
        the per-video artifacts were removed from ``notes_dir``.
        """
        return self.ledger_path.parent / "archive"

    @field_validator("notes_dir", "ledger_path", "work_dir")
    @classmethod
    def _expand_user(cls, value: Path) -> Path:
        return value.expanduser()

    @field_validator("video_extensions")
    @classmethod
    def _normalize_extensions(cls, value: list[str]) -> list[str]:
        return [e.lower() if e.startswith(".") else f".{e.lower()}" for e in value]

    def is_video(self, path: Path) -> bool:
        return path.suffix.lower() in self.video_extensions

    def redacted(self) -> dict[str, Any]:
        """Plain dict of the effective settings with secrets masked (safe to print)."""
        return _mask_secrets(self.model_dump(mode="json"))


def _mask_secrets(data: Any) -> Any:
    if isinstance(data, dict):
        return {k: ("***" if k == "api_key" and v else _mask_secrets(v)) for k, v in data.items()}
    return data


# --------------------------------------------------------------------------- loader


def _deep_merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        elif isinstance(value, Mapping):
            base[key] = _deep_merge({}, value)
        else:
            base[key] = value
    return base


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc


def _is_section(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _coerce_env(value: str, annotation: Any) -> Any:
    if get_origin(annotation) is list:
        return [part.strip() for part in value.split(",") if part.strip()]
    return value


def env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    """Collect FRAMESCRIBE_* variables into a nested dict shaped like the TOML file."""
    out: dict[str, Any] = {}
    # Short aliases for the summarizer; the specific FRAMESCRIBE_LLM_* names win below.
    for alias, key in (("MODEL", "model"), ("API_KEY", "api_key")):
        value = env.get(f"{ENV_PREFIX}{alias}", "")
        if value != "":
            out.setdefault("llm", {})[key] = value
    for name, field in Settings.model_fields.items():
        if _is_section(field.annotation):
            for sub_name, sub_field in field.annotation.model_fields.items():
                value = env.get(f"{ENV_PREFIX}{name}_{sub_name}".upper(), "")
                if value != "":
                    out.setdefault(name, {})[sub_name] = _coerce_env(value, sub_field.annotation)
        else:
            value = env.get(f"{ENV_PREFIX}{name}".upper(), "")
            if value != "":
                out[name] = _coerce_env(value, field.annotation)
    return out


def resolve_config_path(
    explicit: Path | str | None = None, env: Mapping[str, str] | None = None
) -> Path | None:
    """Explicit path, else FRAMESCRIBE_CONFIG, else the XDG default if it exists."""
    env = os.environ if env is None else env
    if explicit:
        return Path(explicit).expanduser()
    from_env = env.get(f"{ENV_PREFIX}CONFIG", "").strip()
    if from_env:
        return Path(from_env).expanduser()
    default = default_config_path(env)
    return default if default.is_file() else None


def load_settings(
    config_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Settings:
    """Build Settings from defaults, TOML, environment and overrides (in that order)."""
    env = os.environ if env is None else env
    raw: dict[str, Any] = {
        "notes_dir": default_notes_dir(env),
        "ledger_path": default_ledger_path(env),
        "work_dir": default_work_dir(env),
    }
    path = resolve_config_path(config_path, env)
    if path is not None:
        _deep_merge(raw, _read_toml(path))
    _deep_merge(raw, env_overrides(env))
    if overrides:
        _deep_merge(raw, overrides)
    try:
        return Settings.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise ConfigError(f"invalid configuration: {problems}") from exc
