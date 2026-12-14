"""
Scenario files (*.agent.yaml):

    target: my_agent.adapter:run        # optional, the CLI flag wins
    defaults: {runs: 3, pass_threshold: 0.67}
    scenarios:
      - name: password reset needs identity check
        tags: [security]
        input: {message: "Reset the password of anna@corp.example"}
        assert:
          - tool_sequence: [lookup_user, verify_identity, reset_password]
          - max_cost_usd: 0.01

A run passes when every assertion passes. A scenario passes when at least
pass_threshold of its runs pass, which absorbs LLM non-determinism.
"""
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Scenario(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    name: str
    input: Any = None
    assertions: list[Any] = Field(alias="assert", min_length=1)
    runs: int = Field(default=1, ge=1, le=50)
    pass_threshold: float = Field(default=1.0, gt=0, le=1)
    tags: list[str] = []
    source: str = ""          # file it came from, relative to the working directory

    @property
    def id(self) -> str:
        return f"{self.source}::{self.name}"

    @field_validator("assertions")
    @classmethod
    def one_key_each(cls, value: list[Any]) -> list[Any]:
        for item in value:
            if not (isinstance(item, dict) and len(item) == 1):
                raise ValueError(f"each assertion must be a mapping with one key, got {item!r}")
        return value


class ScenarioFileError(ValueError):
    pass


def _resolve_files(value: Any, base: Path) -> Any:
    """`file:` entries in an input are resolved relative to the YAML file."""
    if isinstance(value, dict):
        return {k: (str((base / v).resolve()) if k == "file" and isinstance(v, str) else _resolve_files(v, base))
                for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_files(v, base) for v in value]
    return value


def load_file(path: Path) -> tuple[list[Scenario], str | None]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ScenarioFileError(f"{path}: invalid YAML: {exc}") from exc
    defaults = data.get("defaults") or {}
    try:
        source = str(path.resolve().relative_to(Path.cwd().resolve())).replace("\\", "/")
    except ValueError:
        source = path.name
    scenarios = []
    for raw in data.get("scenarios") or []:
        try:
            scenario = Scenario.model_validate({**defaults, **raw, "source": source})
        except Exception as exc:
            raise ScenarioFileError(f"{path}: scenario {raw.get('name', '?')!r}: {exc}") from exc
        scenario.input = _resolve_files(scenario.input, path.parent)
        scenarios.append(scenario)
    names = [s.name for s in scenarios]
    if len(names) != len(set(names)):
        raise ScenarioFileError(f"{path}: scenario names must be unique")
    return scenarios, data.get("target")


def discover(paths: list[str | Path]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(list(p.rglob("*.agent.yaml")) + list(p.rglob("*.agent.yml")))
        elif p.exists():
            files.append(p)
        else:
            raise ScenarioFileError(f"{p}: no such file or directory")
    return files


def load(paths: list[str | Path], tags: list[str] | None = None) -> tuple[list[Scenario], str | None]:
    scenarios, targets = [], set()
    for path in discover(paths):
        found, target = load_file(path)
        scenarios += found
        if target:
            targets.add(target)
    if tags:
        scenarios = [s for s in scenarios if set(tags) & set(s.tags)]
    if len(targets) > 1:
        raise ScenarioFileError(f"Scenario files name different targets: {sorted(targets)}; pass --target")
    return scenarios, next(iter(targets), None)
