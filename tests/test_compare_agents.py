"""The metrics of scripts/compare_agents.py, on results written by hand."""
import csv
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_agents as C  # noqa: E402

HEAD = ["method", "program", "budget_share", "episode", "time_over_start", "compilations", "seconds", "limit_mb", "start_ms", "over", "keys", "moved_mb", "start_fits"]


def write(path, times, over=0.2, method="network, trained"):
    """times: {(program, share): [time or None]}. The first program fits alone at the limit 0.9 only."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(HEAD)
        for (p, s), ts in times.items():
            for e, t in enumerate(ts):
                w.writerow([method, p, s, e, "" if t is None else t, 5, 1.0, 100 * s, 2.0, 0 if t is not None else over, 3, 10, int(s == 0.9)])
    return str(path)


def test_metrics_and_verdicts(tmp_path, capsys):
    cases = [(p, s) for p in range(6) for s in (0.1, 0.9)]
    plan = [write(tmp_path / f"p{k}.csv", {c: [0.5, 0.5] for c in cases}) for k in range(3)]
    alone = [write(tmp_path / f"r{k}.csv", {(p, s): [0.4 if s == 0.9 else None] * 2 for p, s in cases}) for k in range(3)]
    slow = [write(tmp_path / f"s{k}.csv", {c: [0.8, 0.8] for c in cases}) for k in range(3)]
    lines, verdict = C.report(C.parse([f"plan={','.join(plan)}", f"alone={','.join(alone)}", f"slow={','.join(slow)}"]), draws=200, out=tmp_path / "t.csv")
    by = {r["method"]: r for r in lines}
    assert [by[m]["within"] for m in ("plan", "alone", "slow")] == [1, 0.5, 1]
    assert by["alone"]["too_big_met"] == 0 and by["plan"]["too_big_met"] == 1 and by["alone"]["over"] == pytest.approx(0.2)
    assert by["plan"]["time"] == pytest.approx(0.5) and by["alone"]["time"] == pytest.approx(0.4)       # same 6 cases
    assert by["alone"]["mean"] == pytest.approx(0.4) and by["plan"]["keys"] == 3
    # Fitting comes before speed; at equal limits, the faster one.
    assert verdict == {("plan", "alone"): "plan", ("plan", "slow"): "plan", ("alone", "slow"): "slow"}
    assert by["plan"]["hv"] > by["slow"]["hv"] and "slow" in capsys.readouterr().out


def test_equal_methods_are_not_separated(tmp_path):
    cases = [(p, 0.1) for p in range(4)]
    a, b = (write(tmp_path / f"{n}.csv", {c: [0.5 + 0.1 * ((c[0] + k) % 2)] for c in cases}) for k, n in enumerate("ab"))
    _, verdict = C.report(C.parse([f"a={a}", f"b={b}"]), draws=200)
    assert verdict == {("a", "b"): None}


def test_hypervolume():
    assert C.hypervolume([]) == 0 and C.hypervolume([(0, 0)]) == pytest.approx(1)
    assert C.hypervolume([(0, 1), (1, 0)]) == pytest.approx((1.1 * 0.1 + 0.1 * 1.0) / 1.21)
    assert C.hypervolume([(0, 1), (0.5, 1)]) == C.hypervolume([(0, 1)])          # dominated: adds nothing


def test_results_of_before_can_be_read(tmp_path):
    path = tmp_path / "old.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(HEAD[:7]); w.writerow(["network, trained", 0, 0.1, 0, 0.5, 5, 1.0]); w.writerow(["network, trained", 1, 0.1, 0, 0.7, 5, 1.0])
    lines, _ = C.report(C.parse([f"old={path}"]), draws=10)
    assert lines[0]["mean"] == pytest.approx(0.6)
