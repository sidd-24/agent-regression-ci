"""Runs scenarios against a target, repeating each one to measure its pass rate."""
import asyncio
import importlib
import inspect
import os
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from agentci import assertions
from agentci.result import AgentResult, coerce
from agentci.scenario import Scenario


@dataclass
class RunResult:
    passed: bool
    checks: list[dict]
    latency_ms: float
    cost_usd: float
    tokens: int
    tool_calls: list[str]
    error: str | None = None


@dataclass
class ScenarioResult:
    id: str
    name: str
    source: str
    tags: list[str]
    threshold: float
    runs: list[RunResult] = field(default_factory=list)

    @property
    def passed_runs(self) -> int:
        return sum(r.passed for r in self.runs)

    @property
    def pass_rate(self) -> float:
        return self.passed_runs / len(self.runs) if self.runs else 0.0

    @property
    def passed(self) -> bool:
        # thresholds are written with two decimals, so 0.67 must accept 2 of 3 runs (0.667)
        return self.pass_rate >= self.threshold - 0.005

    def failures(self) -> list[str]:
        """Distinct failure messages across runs, most frequent first."""
        counts: dict[str, int] = {}
        for run in self.runs:
            for message in ([run.error] if run.error else []) + [f"{c['assertion']}: {c['message']}" for c in run.checks if not c["passed"]]:
                counts[message] = counts.get(message, 0) + 1
        return [f"{m} ({n}/{len(self.runs)} runs)" for m, n in sorted(counts.items(), key=lambda kv: -kv[1])]

    def as_dict(self) -> dict:
        median = lambda values: round(statistics.median(values), 6) if values else None
        return {
            "id": self.id, "name": self.name, "source": self.source, "tags": self.tags,
            "passed": self.passed, "pass_rate": round(self.pass_rate, 3), "passed_runs": self.passed_runs,
            "total_runs": len(self.runs), "threshold": self.threshold,
            "latency_ms_median": median([r.latency_ms for r in self.runs]),
            "cost_usd_median": median([r.cost_usd for r in self.runs]),
            "tokens_median": median([r.tokens for r in self.runs]),
            "failures": self.failures(),
            "runs": [asdict(r) for r in self.runs],
        }


def load_target(spec: str) -> Callable[[Any], Any]:
    """'package.module:function'. The working directory is importable."""
    module_name, _, attribute = spec.partition(":")
    if not attribute:
        raise ValueError(f"Target must look like 'module:function', got '{spec}'")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    target = getattr(importlib.import_module(module_name), attribute)
    if not callable(target):
        raise TypeError(f"{spec} is not callable")
    return target


async def call_target(target: Callable, value: Any) -> AgentResult:
    start = time.perf_counter()
    if inspect.iscoroutinefunction(target):
        raw = await target(value)
    else:
        raw = await asyncio.to_thread(target, value)
    result = coerce(raw)
    if result.latency_ms is None:
        result.latency_ms = (time.perf_counter() - start) * 1000
    return result


async def run_once(scenario: Scenario, target: Callable, judge) -> RunResult:
    try:
        result = await call_target(target, scenario.input)
    except Exception as exc:
        return RunResult(False, [], 0.0, 0.0, 0, [], error=f"target raised {type(exc).__name__}: {exc}"
                         + ("" if os.getenv("AGENTCI_QUIET_ERRORS") else f"\n{traceback.format_exc(limit=3)}"))
    view = result.view()
    checks = await assertions.evaluate(scenario.assertions, view, judge)
    return RunResult(
        passed=all(c.passed for c in checks), checks=[asdict(c) for c in checks],
        latency_ms=round(result.latency_ms or 0, 1), cost_usd=result.cost_usd,
        tokens=result.input_tokens + result.output_tokens, tool_calls=[c.name for c in result.tool_calls],
    )


async def run_scenario(scenario: Scenario, target: Callable, judge=None, semaphore: asyncio.Semaphore | None = None) -> ScenarioResult:
    assertions.validate(scenario.assertions)
    semaphore = semaphore or asyncio.Semaphore(1)
    result = ScenarioResult(scenario.id, scenario.name, scenario.source, scenario.tags, scenario.pass_threshold)

    async def one() -> RunResult:
        async with semaphore:
            return await run_once(scenario, target, judge)

    result.runs = list(await asyncio.gather(*(one() for _ in range(scenario.runs))))
    return result


def git_info() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, timeout=5).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None
    return {"commit": os.getenv("GITHUB_SHA") or git("rev-parse", "--short", "HEAD"),
            "branch": os.getenv("GITHUB_HEAD_REF") or git("rev-parse", "--abbrev-ref", "HEAD")}


async def run_suite(scenarios: list[Scenario], target_spec: str, judge=None, concurrency: int = 1,
                    progress: Callable[[ScenarioResult], None] | None = None) -> dict:
    for scenario in scenarios:
        assertions.validate(scenario.assertions)
    target = load_target(target_spec)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    started = time.perf_counter()

    async def tracked(scenario: Scenario) -> ScenarioResult:
        result = await run_scenario(scenario, target, judge, semaphore)
        if progress:
            progress(result)
        return result

    results = await asyncio.gather(*(tracked(s) for s in scenarios))
    if judge is not None:
        judge.save()
    runs = [r for s in results for r in s.runs]
    return {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "target": target_spec,
        "git": git_info(),
        "judge": judge.stats() if judge is not None else None,
        "summary": {
            "scenarios": len(results),
            "passed": sum(s.passed for s in results),
            "failed": sum(not s.passed for s in results),
            "runs": len(runs),
            "passed_runs": sum(r.passed for r in runs),
            "cost_usd": round(sum(r.cost_usd for r in runs), 6),
            "wall_clock_s": round(time.perf_counter() - started, 1),
        },
        "scenarios": [s.as_dict() for s in results],
    }
