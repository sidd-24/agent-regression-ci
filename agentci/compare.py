"""
Compares a run against a baseline and decides what counts as a regression.

- A scenario REGRESSED if it passed in the baseline and fails now.
- The overall pass rate is compared with a one-sided Fisher exact test, so a drop
  from 29/30 to 27/30 runs is reported as noise and 29/30 to 18/30 as significant.
  A significant drop counts as a regression even if no single scenario regressed.
- If no scenario of the run is in the baseline, nothing was compared, and that is an error.
- Cost and latency are compared per scenario on the median; an increase above the
  tolerance (default 25 %) is flagged as a budget regression.
"""
from dataclasses import dataclass, field
from math import comb

MIN_LATENCY_DELTA_MS = 200      # ignore jitter below this
MIN_COST_DELTA_USD = 0.0001


def fisher_one_sided(baseline_pass: int, baseline_n: int, current_pass: int, current_n: int) -> float:
    """P-value that the current pass rate is lower than the baseline's (hypergeometric tail)."""
    total, successes = baseline_n + current_n, baseline_pass + current_pass
    if total == 0 or current_n == 0:
        return 1.0
    denominator = comb(total, current_n)
    low = max(0, current_n - (total - successes))
    return min(1.0, sum(comb(successes, x) * comb(total - successes, current_n - x)
                        for x in range(low, current_pass + 1)) / denominator)


@dataclass
class ScenarioDiff:
    id: str
    name: str
    status: str                      # regressed, fixed, passing, failing, new, removed
    baseline_rate: float | None
    current_rate: float | None
    budget: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


@dataclass
class Comparison:
    scenarios: list[ScenarioDiff]
    baseline_runs: tuple[int, int]
    current_runs: tuple[int, int]
    p_value: float
    baseline_commit: str | None
    current_commit: str | None

    @property
    def regressions(self) -> list[ScenarioDiff]:
        return [s for s in self.scenarios if s.status == "regressed"]

    @property
    def budget_regressions(self) -> list[ScenarioDiff]:
        return [s for s in self.scenarios if s.budget]

    @property
    def nothing_compared(self) -> bool:
        return self.current_runs[1] == 0

    @property
    def significant_drop(self) -> bool:
        return self.p_value < 0.05


def _budget(baseline: dict, current: dict, tolerance: float) -> list[str]:
    flags = []
    for key, label, floor, fmt in [("latency_ms_median", "latency", MIN_LATENCY_DELTA_MS, "{:.0f} ms"),
                                   ("cost_usd_median", "cost", MIN_COST_DELTA_USD, "${:.5f}")]:
        old, new = baseline.get(key), current.get(key)
        if old is None or new is None:
            continue
        if new > old * (1 + tolerance) and new - old > floor:
            change = f"+{(new / old - 1):.0%}" if old else "new"
            flags.append(f"{label} {fmt.format(old)} → {fmt.format(new)} ({change})")
    return flags


def compare(baseline: dict, current: dict, tolerance: float = 0.25) -> Comparison:
    old = {s["id"]: s for s in baseline["scenarios"]}
    new = {s["id"]: s for s in current["scenarios"]}
    diffs = []
    for sid in [*new, *(k for k in old if k not in new)]:
        b, c = old.get(sid), new.get(sid)
        if b is None:
            status = "new"
        elif c is None:
            status = "removed"
        elif b["passed"] and not c["passed"]:
            status = "regressed"
        elif not b["passed"] and c["passed"]:
            status = "fixed"
        else:
            status = "passing" if c["passed"] else "failing"
        diffs.append(ScenarioDiff(
            id=sid, name=(c or b)["name"], status=status,
            baseline_rate=b["pass_rate"] if b else None, current_rate=c["pass_rate"] if c else None,
            budget=_budget(b, c, tolerance) if b and c else [],
            failures=c["failures"] if c and not c["passed"] else [],
        ))
    shared = [sid for sid in new if sid in old]
    bp, bn = sum(old[s]["passed_runs"] for s in shared), sum(old[s]["total_runs"] for s in shared)
    cp, cn = sum(new[s]["passed_runs"] for s in shared), sum(new[s]["total_runs"] for s in shared)
    return Comparison(diffs, (bp, bn), (cp, cn), fisher_one_sided(bp, bn, cp, cn),
                      (baseline.get("git") or {}).get("commit"), (current.get("git") or {}).get("commit"))


ICONS = {"regressed": "🔴", "fixed": "🟢", "passing": "✅", "failing": "❌", "new": "🆕", "removed": "➖"}


def to_markdown(comparison: Comparison, current: dict) -> str:
    summary = current["summary"]
    (bp, bn), (cp, cn) = comparison.baseline_runs, comparison.current_runs
    if comparison.nothing_compared:
        headline = "🔴 **Nothing was compared: no scenario of this run is in the baseline.** Was a scenario file renamed or moved?"
    elif comparison.regressions:
        headline = f"🔴 **{len(comparison.regressions)} scenario(s) regressed**"
    elif comparison.significant_drop:
        headline = "🔴 **The overall pass rate dropped significantly**"
    elif comparison.budget_regressions:
        headline = f"🟡 **No behaviour regressions, {len(comparison.budget_regressions)} budget regression(s)**"
    else:
        headline = "✅ **No regressions**"
    rate = lambda p, n: f"{p}/{n} ({p / n:.0%})" if n else "-"
    lines = [
        "## Agent regression report", "",
        headline, "",
        f"| | Baseline (`{comparison.baseline_commit or '?'}`) | This run (`{comparison.current_commit or '?'}`) |",
        "|---|---|---|",
        f"| Runs passed | {rate(bp, bn)} | {rate(cp, cn)} |",
        f"| Scenarios passed | | {summary['passed']}/{summary['scenarios']} |",
        f"| Cost of this run | | ${summary['cost_usd']:.4f} |",
        "",
        f"Change in pass rate: one-sided Fisher exact p = {comparison.p_value:.3f}"
        + (" (**significant drop**)" if comparison.significant_drop else " (not a significant drop)"),
        "",
    ]
    changed = [s for s in comparison.scenarios if s.status in ("regressed", "fixed", "new", "removed", "failing") or s.budget]
    if changed:
        lines += ["| | Scenario | Pass rate | Details |", "|---|---|---|---|"]
        for s in changed:
            before = "-" if s.baseline_rate is None else f"{s.baseline_rate:.0%}"
            after = "-" if s.current_rate is None else f"{s.current_rate:.0%}"
            details = "; ".join(s.budget + s.failures[:2]).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {ICONS[s.status]} {s.status} | {s.name} | {before} → {after} | {details} |")
        lines.append("")
    unchanged = sum(1 for s in comparison.scenarios if s.status == "passing" and not s.budget)
    if unchanged:
        lines.append(f"{unchanged} other scenario(s) passing as before.")
    return "\n".join(lines) + "\n"


def run_markdown(report: dict) -> str:
    """Report for a run without a baseline."""
    summary = report["summary"]
    lines = ["## Agent test report", "",
             f"**{summary['passed']}/{summary['scenarios']} scenarios passed** "
             f"({summary['passed_runs']}/{summary['runs']} runs) · cost ${summary['cost_usd']:.4f}", "",
             "| | Scenario | Pass rate | Median latency | Details |", "|---|---|---|---|---|"]
    for s in report["scenarios"]:
        details = "; ".join(s["failures"][:2]).replace("|", "\\|").replace("\n", " ")
        latency = f"{s['latency_ms_median'] / 1000:.1f} s" if s["latency_ms_median"] is not None else "-"
        lines.append(f"| {'✅' if s['passed'] else '❌'} | {s['name']} | {s['pass_rate']:.0%} | {latency} | {details} |")
    return "\n".join(lines) + "\n"
