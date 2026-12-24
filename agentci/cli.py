"""
agentci run      scenarios/ --target my_agent.adapter:run --out report.json [--md report.md]
agentci compare  baseline.json report.json [--md comment.md] [--fail-on regression|budget|never]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

from agentci import scenario as scenario_loader
from agentci.compare import compare, run_markdown, to_markdown
from agentci.judge import LLMJudge
from agentci.runner import run_suite


def _print_progress(result) -> None:
    mark = "PASS" if result.passed else "FAIL"
    print(f"{mark} {result.pass_rate:>4.0%} {result.id}", flush=True)
    if not result.passed:
        for failure in result.failures()[:3]:
            print(f"       {failure.splitlines()[0]}", flush=True)


def cmd_run(args) -> int:
    scenarios, file_target = scenario_loader.load(args.paths, args.tag)
    target = args.target or file_target
    if not target:
        print("No target: pass --target module:function or set `target:` in the scenario file", file=sys.stderr)
        return 2
    if not scenarios:
        print("No scenarios found", file=sys.stderr)
        return 2
    if args.runs:
        for s in scenarios:
            s.runs = args.runs
    judge = LLMJudge.from_spec(args.judge, Path(args.judge_cache) if args.judge_cache else None)
    report = asyncio.run(run_suite(scenarios, target, judge, args.concurrency, _print_progress))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.md:
        Path(args.md).write_text(run_markdown(report), encoding="utf-8")
    s = report["summary"]
    print(f"\n{s['passed']}/{s['scenarios']} scenarios passed, {s['passed_runs']}/{s['runs']} runs, "
          f"${s['cost_usd']:.4f}, {s['wall_clock_s']} s -> {args.out}")
    return 0 if s["failed"] == 0 or args.no_fail else 1


def cmd_compare(args) -> int:
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    current = json.loads(Path(args.current).read_text(encoding="utf-8"))
    comparison = compare(baseline, current, args.tolerance)
    markdown = to_markdown(comparison, current)
    if args.md:
        Path(args.md).write_text(markdown, encoding="utf-8")
    print(markdown)
    if args.fail_on == "never":
        return 0
    if comparison.nothing_compared:
        return 2
    if comparison.regressions or comparison.significant_drop:
        return 1
    if args.fail_on == "budget" and comparison.budget_regressions:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentci", description="Regression tests for LLM agents")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run scenarios and write a JSON report")
    run.add_argument("paths", nargs="+", help="*.agent.yaml files or directories")
    run.add_argument("--target", help="module:function that runs the agent on a scenario input")
    run.add_argument("--out", default="agentci-report.json")
    run.add_argument("--md", help="also write a Markdown report")
    run.add_argument("--judge", help="groq:<model> or anthropic:<model> (default: $AGENTCI_JUDGE)")
    run.add_argument("--judge-cache", default=".agentci/judge-cache.json")
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--runs", type=int, help="override runs per scenario")
    run.add_argument("--tag", action="append", help="only scenarios with this tag (repeatable)")
    run.add_argument("--no-fail", action="store_true", help="exit 0 even if scenarios fail")
    run.set_defaults(func=cmd_run)

    cmp = sub.add_parser("compare", help="compare a report with a baseline")
    cmp.add_argument("baseline")
    cmp.add_argument("current")
    cmp.add_argument("--md", help="write the Markdown comparison (e.g. for a PR comment)")
    cmp.add_argument("--tolerance", type=float, default=0.25, help="allowed median cost/latency increase")
    cmp.add_argument("--fail-on", choices=["regression", "budget", "never"], default="regression")
    cmp.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):    # piped output on Windows defaults to cp1252, which has no emoji
        stream.reconfigure(encoding="utf-8")
    try:
        return args.func(args)
    except scenario_loader.ScenarioFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
