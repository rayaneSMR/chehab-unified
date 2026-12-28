"""The final tests of a training (scripts/train_agent_small.py): one that is blocked must not block the job."""
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "RL"), str(ROOT / "RL" / "pytrs")]
import train_agent_small as T  # noqa: E402


class Pool:
    """Answers the first tasks, then nothing."""
    stopped = False

    def __init__(self, answers):
        self.answers = answers

    def imap(self, _, tasks):
        given = iter(tasks[:self.answers])

        class Answers:
            def next(self, timeout):
                task = next(given, None)
                if task is None:
                    raise multiprocessing.TimeoutError
                return task[2], task[3], 0.5, [], (3, 1.0)
        return Answers()

    def terminate(self):
        self.stopped = True


def test_a_blocked_test_keeps_the_other_results(capsys):
    shares, named = (0.1, 0.9), [("one", ""), ("two", "")]
    pool = Pool(100)
    results, efforts = {}, {}
    results["random actions"], efforts["random actions"] = T.evaluate(pool, "random actions", 2, shares, 3)
    assert not pool.stopped and all(len(x) == 3 for x in results["random actions"].values())
    blocked = Pool(1)
    name = "network, trained, best choice"
    results[name], efforts[name] = T.evaluate(blocked, name, 2, shares, 1)
    assert blocked.stopped and sum(map(len, results[name].values())) == 1
    T.report("RESULT", results, efforts, named)
    out = capsys.readouterr().out
    assert "WARNING" in out and "mean over 4 cases" in out and "incomplete: 1 cases of 4" in out and "none" in out
