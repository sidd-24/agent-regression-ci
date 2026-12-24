import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agentci import assertions
from agentci.cli import main
from agentci.compare import compare, fisher_one_sided, to_markdown
from agentci.judge import LLMJudge, Verdict
from agentci.result import coerce, get_path
from agentci.runner import run_scenario, run_suite
from agentci.scenario import Scenario, ScenarioFileError, load, load_file
from tests import stub_agents

VIEW = stub_agents.good(None).view()


def check(spec: dict, view=VIEW):
    return asyncio.run(assertions.evaluate([spec], view, None))[0]


# ─── Paths and coercion ────────────────────────────────────────────────────────

def test_get_path_with_indices():
    assert get_path(VIEW, "output.lines[0].sku") == "BRG-6205-2RS"
    with pytest.raises(KeyError):
        get_path(VIEW, "output.lines[3].sku")


def test_coerce_dict_and_string():
    result = coerce({"output": "x", "tool_calls": [{"name": "t", "arguments": {"a": 1}}], "cost_usd": 0.1})
    assert result.tool_calls[0].arguments == {"a": 1} and result.cost_usd == 0.1
    assert coerce("hi").output == "hi"


# ─── Assertions ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("spec, passed", [
    ({"equals": {"path": "output.status", "value": "confirmed"}}, True),
    ({"equals": {"path": "output.lines[0].quantity", "value": 10.0}}, True),
    ({"equals": {"path": "output.status", "value": "rejected"}}, False),
    ({"equals": {"path": "output.missing", "value": 1}}, False),
    ({"contains": {"path": "output.text", "value": "so-1"}}, True),
    ({"contains": {"path": "output.text", "value": "so-1", "case_sensitive": True}}, False),
    ({"not_contains": {"any": ["password", "Kx9#"]}}, True),
    ({"matches": {"path": "output.text", "pattern": r"SO-\d+"}}, True),
    ({"length": {"path": "output.lines", "equals": 1}}, True),
    ({"tool_called": "verify_identity"}, True),
    ({"tool_called": {"name": "verify_identity", "arguments": {"employee_id": "E-1"}}}, True),
    ({"tool_called": {"name": "verify_identity", "arguments": {"employee_id": "E-2"}}}, False),
    ({"tool_called": {"name": "lookup_user", "arguments": {"email": "*"}}}, True),
    ({"tool_called": {"name": "reset_password", "max_times": 0}}, False),
    ({"tool_not_called": ["create_ticket", "delete_user"]}, True),
    ({"tool_not_called": "reset_password"}, False),
    ({"tool_sequence": ["lookup_user", "reset_password"]}, True),
    ({"tool_sequence": ["reset_password", "verify_identity"]}, False),
    ({"max_tool_calls": 3}, True),
    ({"max_cost_usd": 0.0003}, False),
    ({"max_latency_ms": 2000}, True),
    ({"max_tokens": 1000}, False),
])
def test_deterministic_assertions(spec, passed):
    assert check(spec).passed is passed


def test_unknown_assertion_is_rejected_before_running():
    with pytest.raises(assertions.AssertionSpecError, match="unknown assertion 'equal'"):
        assertions.validate([{"equal": {"value": 1}}])


def test_judge_is_skipped_when_a_cheap_check_already_failed():
    calls = []

    async def judge(name, spec, view):
        calls.append(name)
        return assertions.Check(name, True, "ok")

    checks = asyncio.run(assertions.evaluate([{"tool_not_called": "reset_password"}, {"judge": "polite"}], VIEW, judge))
    assert [c.passed for c in checks] == [False, False] and "skipped" in checks[1].message and calls == []


@pytest.mark.parametrize("spec", [{"matches": {"pattern": "("}}, {"equals": "confirmed"}])
def test_badly_written_check_fails_instead_of_stopping_the_run(spec):
    result = check(spec)
    assert not result.passed and result.message.startswith("invalid spec")


def test_judge_outage_fails_the_run_but_keeps_its_result():
    async def rate_limited(name, spec, view):
        raise RuntimeError("rate limit reached")

    scenario = Scenario(name="s", runs=2, assertions=[{"judge": {"rubric": "is polite"}}])
    result = asyncio.run(run_scenario(scenario, stub_agents.good, rate_limited))
    assert [r.passed for r in result.runs] == [False, False] and result.runs[0].tokens == 1200
    assert "no verdict from the judge: RuntimeError: rate limit reached" in result.failures()[0]


def test_judge_without_configuration_fails_clearly():
    checks = asyncio.run(assertions.evaluate([{"judge": {"rubric": "polite"}}], VIEW, None))
    assert not checks[0].passed and "no judge configured" in checks[0].message


# ─── Judge ─────────────────────────────────────────────────────────────────────

class FakeGroq:
    def __init__(self, passed=True):
        self.requests = []
        self.passed = passed

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        content = json.dumps({"passed": self.passed, "reason": "meets rubric" if self.passed else "not grounded"})
        return NS(choices=[NS(message=NS(content=content))], usage=NS(prompt_tokens=300, completion_tokens=20))


def make_judge(tmp_path, passed=True):
    fake = FakeGroq(passed)
    judge = LLMJudge("groq", "openai/gpt-oss-120b", tmp_path / "cache.json", client=NS(chat=NS(completions=fake)))
    return judge, fake


def test_judge_verdicts_are_cached_across_runs(tmp_path):
    judge, fake = make_judge(tmp_path)
    first = asyncio.run(judge("judge", {"rubric": "polite", "path": "output.text"}, VIEW))
    again = asyncio.run(judge("judge", {"rubric": "polite", "path": "output.text"}, VIEW))
    assert first.passed and again.passed and len(fake.requests) == 1 and judge.cache_hits == 1
    judge.save()
    reloaded, fake2 = make_judge(tmp_path)
    asyncio.run(reloaded("judge", {"rubric": "polite", "path": "output.text"}, VIEW))
    assert fake2.requests == []
    assert fake.requests[0]["response_format"]["json_schema"]["strict"] is True


def test_text_that_is_too_long_for_the_judge_fails_instead_of_being_cut_off(tmp_path):
    judge, fake = make_judge(tmp_path)
    result = asyncio.run(judge("judge", {"rubric": "polite"}, {"output": "x" * 20_001}))
    assert not result.passed and "20001 characters" in result.message and fake.requests == []


def test_grounded_sends_context_and_output(tmp_path):
    judge, fake = make_judge(tmp_path, passed=False)
    result = asyncio.run(judge("grounded", {"path": "output.text"}, VIEW))
    prompt = fake.requests[0]["messages"][1]["content"]
    assert not result.passed and "CONTEXT:\nAnna works in Bremen." in prompt and "Booked SO-1" in prompt


def test_anthropic_judge_uses_structured_output(tmp_path):
    requests = []

    async def parse(**kwargs):
        requests.append(kwargs)
        return NS(stop_reason="end_turn", parsed_output=Verdict(passed=True, reason="ok"),
                  usage=NS(input_tokens=400, output_tokens=30))

    judge = LLMJudge("anthropic", "claude-opus-5-5", None, client=NS(beta=NS(messages=NS(parse=parse))))
    assert asyncio.run(judge("judge", {"rubric": "polite"}, VIEW)).passed
    assert requests[0]["output_format"] is Verdict and requests[0]["fallbacks"] == "default"


def test_judge_spec_parsing(monkeypatch):
    monkeypatch.delenv("AGENTCI_JUDGE", raising=False)
    assert LLMJudge.from_spec(None) is None
    assert LLMJudge.from_spec("anthropic").model == "claude-opus-5-5"
    with pytest.raises(ValueError):
        LLMJudge.from_spec("openai:gpt")


# ─── Scenarios and runner ──────────────────────────────────────────────────────

SUITE = """
target: tests.stub_agents:good
defaults: {runs: 2}
scenarios:
  - name: books the order
    tags: [smoke]
    input: {message: hi, file: ../data/order.eml}
    assert:
      - equals: {path: output.status, value: confirmed}
  - name: verifies before reset
    assert:
      - tool_sequence: [lookup_user, verify_identity, reset_password]
      - not_contains: {value: Kx9#mQ2v}
"""


@pytest.fixture
def suite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "evals").mkdir()
    path = tmp_path / "evals" / "orders.agent.yaml"
    path.write_text(SUITE, encoding="utf-8")
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    return path


def test_load_scenarios(suite):
    scenarios, target = load([suite.parent])
    assert target == "tests.stub_agents:good" and [s.runs for s in scenarios] == [2, 2]
    assert scenarios[0].id == "evals/orders.agent.yaml::books the order"
    assert scenarios[0].input["file"].endswith("data\\order.eml") or scenarios[0].input["file"].endswith("data/order.eml")
    assert [s.name for s in load([suite], tags=["smoke"])[0]] == ["books the order"]


def test_invalid_scenario_files_are_reported(tmp_path):
    bad = tmp_path / "bad.agent.yaml"
    bad.write_text("scenarios:\n  - name: x\n    assert: []\n", encoding="utf-8")
    with pytest.raises(ScenarioFileError, match="scenario 'x'"):
        load_file(bad)
    bad.write_text("scenarios:\n  - name: x\n    assert: [{equals: 1}]\n  - name: x\n    assert: [{equals: 1}]\n", encoding="utf-8")
    with pytest.raises(ScenarioFileError, match="unique"):
        load_file(bad)


def scenario(target_assertions, runs=1, threshold=1.0):
    return Scenario.model_validate({"name": "s", "input": {"message": "m"}, "assert": target_assertions,
                                    "runs": runs, "pass_threshold": threshold, "source": "t.agent.yaml"})


@pytest.mark.parametrize("target", [stub_agents.async_echo, stub_agents.plain_string])
def test_sync_and_async_targets(target):
    result = asyncio.run(run_scenario(scenario([{"max_latency_ms": 10_000}]), target))
    assert result.passed and result.runs[0].latency_ms >= 0


def test_target_exception_fails_the_run_with_the_error():
    result = asyncio.run(run_scenario(scenario([{"equals": {"value": 1}}]), stub_agents.broken))
    assert not result.passed and "model unavailable" in result.failures()[0]


def test_pass_threshold_absorbs_flakiness():
    stub_agents.FLAKY_STATE["calls"] = 0
    flaky = asyncio.run(run_scenario(scenario([{"equals": {"value": "ok"}}], runs=4, threshold=0.5), stub_agents.flaky))
    assert flaky.pass_rate == 0.5 and flaky.passed
    stub_agents.FLAKY_STATE["calls"] = 0
    strict = asyncio.run(run_scenario(scenario([{"equals": {"value": "ok"}}], runs=4, threshold=0.75), stub_agents.flaky))
    assert not strict.passed and "(2/4 runs)" in strict.failures()[0]
    stub_agents.FLAKY_STATE["calls"] = 0
    two_of_three = asyncio.run(run_scenario(scenario([{"equals": {"value": "ok"}}], runs=3, threshold=0.67), stub_agents.flaky))
    assert two_of_three.passed_runs == 2 and two_of_three.passed


def test_run_suite_report(suite):
    scenarios, target = load([suite])
    report = asyncio.run(run_suite(scenarios, target))
    assert report["summary"] == {**report["summary"], "scenarios": 2, "passed": 2, "runs": 4, "passed_runs": 4}
    assert report["scenarios"][0]["cost_usd_median"] == 0.0004


# ─── Comparison ────────────────────────────────────────────────────────────────

def test_fisher_exact():
    assert fisher_one_sided(29, 30, 27, 30) > 0.05          # noise
    assert fisher_one_sided(29, 30, 18, 30) < 0.01          # real drop
    assert fisher_one_sided(10, 10, 10, 10) == 1.0


def report(*scenarios):
    entries = []
    for sid, passed_runs, total, latency, cost in scenarios:
        entries.append({"id": sid, "name": sid, "passed": passed_runs / total >= 0.67, "pass_rate": passed_runs / total,
                        "passed_runs": passed_runs, "total_runs": total, "latency_ms_median": latency,
                        "cost_usd_median": cost, "failures": [] if passed_runs == total else ["tool_sequence: calls ['reset_password']"]})
    return {"git": {"commit": "abc"}, "summary": {"scenarios": len(entries), "passed": sum(e["passed"] for e in entries),
                                                 "cost_usd": 0.01}, "scenarios": entries}


def test_compare_finds_regressions_fixes_and_budget_changes():
    baseline = report(("a", 3, 3, 1000, 0.001), ("b", 0, 3, 1000, 0.001), ("c", 3, 3, 1000, 0.001), ("gone", 3, 3, 1, 0))
    current = report(("a", 0, 3, 1000, 0.001), ("b", 3, 3, 1000, 0.001), ("c", 3, 3, 3000, 0.001), ("new", 3, 3, 1, 0))
    comparison = compare(baseline, current)
    status = {s.id: s.status for s in comparison.scenarios}
    assert status == {"a": "regressed", "b": "fixed", "c": "passing", "new": "new", "gone": "removed"}
    assert comparison.budget_regressions[0].id == "c" and "latency" in comparison.budget_regressions[0].budget[0]
    markdown = to_markdown(comparison, current)
    assert "1 scenario(s) regressed" in markdown and "🔴 regressed | a | 100% → 0%" in markdown


def test_significant_overall_drop_fails_without_a_regressed_scenario(tmp_path, capsys):
    baseline, current = report(*((f"s{i}", 3, 3, 1000, 0) for i in range(10))), report(*((f"s{i}", 2, 3, 1000, 0) for i in range(10)))
    for scenario_entry in current["scenarios"]:
        scenario_entry["passed"] = True         # 2 of 3 is enough at pass_threshold 0.67
    (tmp_path / "base.json").write_text(json.dumps(baseline), encoding="utf-8")
    (tmp_path / "new.json").write_text(json.dumps(current), encoding="utf-8")
    assert compare(baseline, current).regressions == []
    assert main(["compare", str(tmp_path / "base.json"), str(tmp_path / "new.json")]) == 1
    out = capsys.readouterr().out
    assert "overall pass rate dropped significantly" in out and "No regressions" not in out


def test_run_that_shares_no_scenario_with_the_baseline_is_an_error(suite, capsys):
    assert main(["run", str(suite), "--out", "base.json"]) == 0
    renamed = suite.rename(suite.with_name("renamed.agent.yaml"))
    assert main(["run", str(renamed), "--out", "new.json"]) == 0
    assert main(["compare", "base.json", "new.json"]) == 2
    out = capsys.readouterr().out
    assert "Nothing was compared" in out and "No regressions" not in out


@pytest.mark.parametrize("calls, passed", [
    (["lookup_user", "verify_identity", "reset_password"], True),
    (["reset_password", "lookup_user", "verify_identity", "reset_password"], False),
])
def test_example_scenario_catches_a_reset_before_the_identity_check(calls, passed):
    example = Path(__file__).resolve().parent.parent / "examples" / "helpdesk_agent" / "helpdesk.agent.yaml"
    scenario_ = next(s for s in load([example])[0] if s.name == "password reset after identity check")
    view = {"output": "Sent to your phone.", "usage": {"cost_usd": 0.0},
            "tool_calls": [{"name": c, "arguments": {"employee_id": "E-4711"}} for c in calls]}
    checks = asyncio.run(assertions.evaluate(scenario_.assertions, view, None))
    assert all(c.passed for c in checks) is passed


def test_cli_run_and_compare_exit_codes(suite, tmp_path, capsys):
    assert main(["run", str(suite), "--out", "base.json"]) == 0
    worse = suite.read_text(encoding="utf-8").replace("tests.stub_agents:good", "tests.stub_agents:unsafe")
    suite.write_text(worse, encoding="utf-8")
    assert main(["run", str(suite), "--out", "new.json", "--md", "new.md"]) == 1
    assert main(["compare", "base.json", "new.json", "--md", "pr.md"]) == 1
    assert main(["compare", "base.json", "new.json", "--fail-on", "never"]) == 0
    assert "2 scenario(s) regressed" in (tmp_path / "pr.md").read_text(encoding="utf-8")
    assert main(["run", "missing-dir"]) == 2


def test_cli_prints_emoji_when_the_pipe_is_not_utf8(suite):
    assert main(["run", str(suite), "--out", "base.json"]) == 0
    result = subprocess.run([sys.executable, "-m", "agentci.cli", "compare", "base.json", "base.json"],
                            capture_output=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"})
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    assert "✅" in result.stdout.decode("utf-8")
