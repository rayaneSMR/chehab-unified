"""Which actions of the single agent help? Goes through every step of every saved episode (agent_log.py).
Only reads files.

    python scripts/analyze_agent_actions.py FOLDER              the episodes of the trained agent in the final test
    python scripts/analyze_agent_actions.py FOLDER --training   the last fifth of the training
    python scripts/analyze_agent_actions.py FOLDER --program 4

For each action: how often it makes the program faster, slower, changes nothing at all, breaks the memory limit
or repairs it, and the mean change of the time, in % of the starting plan's. Then the same for each rewrite rule,
the steps that go back to a state already seen in the episode, and the steps taken after the best program."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import lzma
from pathlib import Path


def read_steps(path):
    """The episodes of a file of steps, one by one, with every expression (as RL/fhe_rl/agent_log.py, without its imports)."""
    with (gzip if path.suffix == ".gz" else lzma).open(path, "rt", encoding="utf8") as lines:
        for line in lines:
            episode = json.loads(line)
            last = episode["start"] and episode["start"]["expression"]
            for step in episode["steps"]:
                if step["state"]:
                    if step["state"]["expression"] == "=":
                        step["state"]["expression"] = last
                    last = step["state"]["expression"]
            yield episode


def steps_file(folder, name):
    """<name>_steps.jsonl.xz, or .gz for the first logs."""
    new = folder / f"{name}_steps.jsonl.xz"
    return new if new.exists() else folder / f"{name}_steps.jsonl.gz"


def key(state):
    """What the compiler receives: the operations in their order and what is out. Not the expression, which an
    identity rewrite changes without changing the program."""
    return json.dumps([state["operations"], state["memory_mb"], state["intervals"]])


class Tally:
    def __init__(self):
        self.n = self.faster = self.slower = self.nothing = self.breaks = self.repairs = self.undone = 0
        self.change = 0.0

    def add(self, before, after, start, undone):
        change = 100 * (after["time_ms"] - before["time_ms"]) / start
        self.n += 1
        self.change += change
        self.faster += change < -1e-3
        self.slower += change > 1e-3
        self.nothing += key(before) == key(after)
        self.breaks += before["fits"] and not after["fits"]
        self.repairs += after["fits"] and not before["fits"]
        self.undone += undone

    def line(self, name, total):
        share = lambda x: f"{100 * x / self.n:7.0f}%"
        return (f"{name[:34]:34s} {self.n:7d} {100 * self.n / total:5.1f}% {share(self.faster)} {share(self.slower)} {share(self.nothing)} "
                f"{share(self.breaks)} {share(self.repairs)} {share(self.undone)} {self.change / self.n:+9.2f}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("--training", action="store_true")
    a.add_argument("--program", type=int)
    a.add_argument("--rules", type=int, default=25, help="how many rules to show")
    a = a.parse_args()
    files = sorted(f for f in a.folder.glob("*_steps.jsonl.?z")
                   if ("_eval_" not in f.name if a.training else "_eval_trained_steps." in f.name))
    if not files:
        raise SystemExit(f"no saved steps in {a.folder}")
    for f in files:
        first = 0
        if a.training:
            first = sum(1 for _ in read_steps(f)) * 4 // 5
        kinds, rules = defaultdict(Tally), defaultdict(Tally)
        episodes = total = back = late = pairs = 0
        ends, best_at, missed = Counter(), [], []
        for number, e in enumerate(read_steps(f)):
            if number < first:
                continue
            if a.program is not None and e["program"] != a.program or not e["start"]:
                continue
            episodes += 1
            before, seen, start = e["start"], {key(e["start"])}, e["start_ms"]
            fastest = start
            best, best_step, previous = (start if before["fits"] else float("inf")), 0, ""
            for i, s in enumerate(e["steps"], 1):
                after, words = s["state"], s["action"].split()
                kinds[words[0]].add(before, after, start, s["undone"])
                if words[0] == "REWRITE":
                    rules[words[1].rstrip(",")].add(before, after, start, s["undone"])
                now = key(after)
                if words[0] != "END":
                    back += now in seen and now != key(before)
                what = s["action"].split(" ", 1)[-1]
                pairs += words[0] in ("KEEP", "OFFLOAD") and previous == {"KEEP": "OFFLOAD ", "OFFLOAD": "KEEP "}[words[0]] + what
                previous = s["action"]
                seen.add(now)
                if after["fits"] and after["time_ms"] < best * (1 - 1e-9):
                    best, best_step = after["time_ms"], i
                fastest = min(fastest, after["time_ms"])
                before = after
            total += len(e["steps"])
            late += len(e["steps"]) - best_step
            best_at.append(best_step)
            if best < float("inf"):
                missed.append((best / start, fastest / start))
            ends["END" if e["steps"][-1]["action"] == "END" else "no more steps"] += 1
        if not total:
            print(f"{f.name}: no episode")
            continue
        print(f"\n== {f.name[:-len('_steps.jsonl.xz')]}{' (last fifth)' if a.training else ''}: {episodes} episodes, {total} steps")
        head = f"{'':34s} {'times':>7s} {'share':>6s} {'faster':>8s} {'slower':>8s} {'nothing':>8s} {'breaks':>8s} {'repairs':>8s} {'undone':>8s} {'change %':>9s}"
        print(head)
        for k in ("REWRITE", "DECOMPOSE_KEY", "OFFLOAD", "KEEP", "REORDER", "END"):
            if kinds[k].n:
                print(kinds[k].line(k, total))
        print(f"\nREWRITE by rule, the most used first\n{head}")
        for k, t in sorted(rules.items(), key=lambda x: -x[1].n)[:a.rules]:
            print(t.line(k, total))
        rare = sorted((t.change / t.n, k, t.n) for k, t in rules.items() if t.change < 0)[:8]
        print("\nrules that save the most, per use: " + ("; ".join(f"{k} {c:+.1f}% ({n} times)" for c, k, n in rare) or "none"))
        print(f"\nsteps that go back to a program and plan already seen: {100 * back / total:.0f}%, of which KEEP and OFFLOAD of the same data one after the other: {100 * pairs / total:.0f}%")
        print(f"best program met at step {sum(best_at) / episodes:.0f} on average; steps taken after it: {100 * late / total:.0f}%")
        if missed:
            print(f"time / starting plan: {sum(x for x, _ in missed) / len(missed):.3f} for the best program that fits, "
                  f"{sum(x for _, x in missed) / len(missed):.3f} for the fastest one met, fitting or not")
        print("end of the episodes: " + ", ".join(f"{k} {v}" for k, v in ends.items()))


if __name__ == "__main__":
    main()
