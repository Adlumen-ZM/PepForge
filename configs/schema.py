"""Validated PepForge experiment configuration and deterministic overrides.

The runner image supplies Pydantic v2 and PyYAML through the ``pipeline``
dependency group. Imports produce actionable errors when this module is used
in a minimal host environment instead.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

try:
    import yaml
except ImportError as exc:  # pragma: no cover - depends on the host environment
    raise ImportError(
        "PepForge configuration requires PyYAML (the 'pipeline' dependency group)."
    ) from exc

try:
    from pydantic import BaseModel, ConfigDict, Field, model_validator
except ImportError as exc:  # pragma: no cover - depends on the host environment
    raise ImportError(
        "PepForge configuration requires Pydantic v2 (the 'pipeline' dependency group)."
    ) from exc


class _StrictModel(BaseModel):
    """Reject misspelled or unsupported configuration keys."""

    model_config = ConfigDict(extra="forbid")


class ExperimentConfig(_StrictModel):
    name: str = Field(default="pepforge_full", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    seed: int = 42


class BackendConfig(_StrictModel):
    kind: Literal["claude_sdk", "codex_sdk", "pure_api"] = "claude_sdk"
    model: str = ""
    # Used only by the generic pure-API backend. SDK backends select their
    # provider by ``kind`` and must not receive provider-specific SDK options.
    provider: Literal["anthropic", "openai"] | None = None
    max_turns: int = Field(default=30, ge=1)
    timeout_sec: int = Field(default=300, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    reasoning_effort: Literal[
        "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"
    ] = "medium"

    @model_validator(mode="after")
    def validate_provider(self) -> "BackendConfig":
        if self.kind != "pure_api" and self.provider is not None:
            raise ValueError("backend.provider is mutually exclusive with SDK backend kinds")
        return self


class DockerConfig(_StrictModel):
    image: str = Field(default="pepforge-runner:v0.1.0", min_length=1)
    profile: str = Field(default="pepforge", min_length=1)
    memory: str = Field(default="2g", pattern=r"^[0-9]+(?:\.[0-9]+)?[bkmgBKMG]$")
    cpus: str = "2.0"
    mount_cache: str = Field(default="ro_t4", min_length=1)

    @model_validator(mode="after")
    def validate_cpus(self) -> "DockerConfig":
        try:
            cpus = float(self.cpus)
        except ValueError as exc:
            raise ValueError("docker.cpus must be a positive number encoded as a string") from exc
        if cpus <= 0:
            raise ValueError("docker.cpus must be greater than zero")
        return self


class ReviewGateConfig(_StrictModel):
    min_s_rev: float = Field(default=0.90, ge=0.0, le=1.0)
    require_c_seq_one: bool = True
    require_c_val_one: bool = True
    min_c_comp: float = Field(default=0.50, ge=0.0, le=1.0)


ContractSource = Literal["zero_shot", "auto", "agent_hitl", "human_hap", "external"]


class AblationConfig(_StrictModel):
    enable_co_design: bool = True
    co_design_max_rounds: int = Field(default=6, ge=1)
    enable_test_refine: bool = True
    test_refine_max_rounds: int = Field(default=3, ge=1)
    enable_screen: bool = True
    vision_mode: Literal["never", "risk_flag", "always"] = "risk_flag"
    enable_review_loop: bool = True
    review_max_rounds: int = Field(default=3, ge=1)
    review_gate: ReviewGateConfig = Field(default_factory=ReviewGateConfig)
    enable_mcp_gate: bool = True
    per_paper_sandbox: bool = True
    contract_source: ContractSource = "agent_hitl"
    external_contract_path: Path | None = None

    @model_validator(mode="after")
    def validate_contract_source(self) -> "AblationConfig":
        external_sources = {"external", "human_hap"}
        if self.external_contract_path is not None and self.contract_source not in external_sources:
            raise ValueError(
                "ablation.external_contract_path requires contract_source "
                "'external' or 'human_hap'"
            )
        if self.contract_source == "external" and self.external_contract_path is None:
            raise ValueError(
                "ablation.external_contract_path is required when contract_source is 'external'"
            )
        return self


class PromptsConfig(_StrictModel):
    agent_variant: str = Field(default="default", min_length=1)
    skill_enabled: bool = True


class PepForgeConfig(_StrictModel):
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    backend: BackendConfig = Field(default_factory=BackendConfig)
    docker: DockerConfig = Field(default_factory=DockerConfig)
    ablation: AblationConfig = Field(default_factory=AblationConfig)
    prompts: PromptsConfig = Field(default_factory=PromptsConfig)

    @model_validator(mode="after")
    def validate_profile_and_skill(self) -> "PepForgeConfig":
        if self.docker.profile == "blank" and self.prompts.skill_enabled:
            raise ValueError(
                "prompts.skill_enabled=true is mutually exclusive with docker.profile='blank'"
            )
        return self


_CONFIG_DIR = Path(__file__).resolve().parent
BASE_CONFIG_PATH = _CONFIG_DIR / "base.yaml"


def _read_yaml_mapping(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
    except FileNotFoundError as exc:
        raise ValueError(f"Configuration file does not exist: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in configuration file {path}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Cannot read configuration file {path}: {exc}") from exc

    if not isinstance(value, Mapping):
        raise ValueError(f"Configuration file must contain a YAML mapping: {path}")
    return dict(value)


def _deep_merge(base: Mapping[str, Any], delta: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings without mutating either input."""

    result = copy.deepcopy(dict(base))
    for key, value in delta.items():
        if not isinstance(key, str):
            raise ValueError(f"Configuration keys must be strings, got {key!r}")
        if key in result and isinstance(result[key], Mapping) and isinstance(value, Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _override_items(overrides: Iterable[str] | Mapping[str, Any] | str | None) -> list[tuple[str, Any]]:
    if overrides is None:
        return []
    if isinstance(overrides, Mapping):
        return list(overrides.items())
    if isinstance(overrides, str):
        overrides = [overrides]

    parsed: list[tuple[str, Any]] = []
    for item in overrides:
        if not isinstance(item, str):
            raise ValueError(f"CLI override must be a string in 'a.b=value' form, got {item!r}")
        key, separator, raw_value = item.partition("=")
        key = key.strip()
        if not separator or not key or any(not part for part in key.split(".")):
            raise ValueError(f"Invalid override {item!r}; expected non-empty 'a.b=value'")
        try:
            value = yaml.safe_load(raw_value)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML value in override {item!r}: {exc}") from exc
        parsed.append((key, value))
    return parsed


def _apply_override(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    target = config
    for part in parts[:-1]:
        current = target.get(part)
        if current is None:
            target[part] = {}
        elif not isinstance(current, Mapping):
            raise ValueError(f"Cannot apply override {dotted_key!r}: {part!r} is not a mapping")
        target = target[part]
    target[parts[-1]] = copy.deepcopy(value)


def load_config(
    preset_path: str | Path | None = None,
    overrides: Iterable[str] | Mapping[str, Any] | str | None = None,
) -> PepForgeConfig:
    """Load base YAML, an optional preset delta, then dotted CLI overrides.

    String overrides use YAML value syntax, so ``false``, ``3``, ``null``, and
    quoted strings retain their intended types. Later overrides win. Pydantic
    performs the final type and cross-field validation on the complete result.
    """

    merged = _read_yaml_mapping(BASE_CONFIG_PATH)
    if preset_path is not None:
        merged = _deep_merge(merged, _read_yaml_mapping(Path(preset_path)))
    for key, value in _override_items(overrides):
        _apply_override(merged, key, value)
    return PepForgeConfig.model_validate(merged)


def dump_resolved_config(cfg: PepForgeConfig, run_dir: str | Path) -> Path:
    """Write the validated, fully resolved configuration as UTF-8 JSON."""

    if not isinstance(cfg, PepForgeConfig):
        raise TypeError("cfg must be a validated PepForgeConfig instance")
    destination = Path(run_dir)
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / "resolved_config.json"
    payload = json.dumps(
        cfg.model_dump(mode="json"),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(payload + "\n")
    return output_path


__all__ = [
    "AblationConfig",
    "BackendConfig",
    "BASE_CONFIG_PATH",
    "DockerConfig",
    "ExperimentConfig",
    "PepForgeConfig",
    "PromptsConfig",
    "ReviewGateConfig",
    "dump_resolved_config",
    "load_config",
]
