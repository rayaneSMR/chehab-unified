"""Shows the episodes saved by the training of the single agent (RL/fhe_rl/agent_log.py). Only reads files,
also while the training runs.

    python scripts/show_agent_episodes.py FOLDER                          progress of the training, in 20 parts
    python scripts/show_agent_episodes.py FOLDER --program 3              the same for one program
    python scripts/show_agent_episodes.py FOLDER --last 30                the last episodes, one line each
    python scripts/show_agent_episodes.py FOLDER --episode 1200           every step of one episode
    python scripts/show_agent_episodes.py FOLDER --episode 1200 --states  the same, with the whole state after each step
    python scripts/show_agent_episodes.py FOLDER --eval ...               the episodes of the final comparison instead"""
import argparse
import csv
import gzip
import json
import lzma
from pathlib import Path

ACTIONS = ("REWRITE", "DECOMPOSE_KEY", "OFFLOAD", "KEEP", "REORDER", "END")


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


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def show_state(s):
    print(f"        expression  {s['expression']}")
    print(f"        time {s['time_ms']} ms = {s['compute_ms']} of computation + transfers of {s['moved_mb']} MB | peak {s['peak_mb']} MB, "
          f"{'fits' if s['fits'] else 'does NOT fit'}")
    print("        operations  " + "  ".join(f"{i}:{o}{tuple(d) if d else ''} {m}MB" for i, ((o, d), m) in enumerate(zip(s["operations"], s["memory_mb"]))))
    for where in ("in", "out"):
        some = [f"{d} [{a} to {b}{' next run' if w else ''}, {mb} MB]" for d, a, b, w, mb, x in s["intervals"] if x == where]
        print(f"        kept {where:3s}    {'; '.join(some) or 'nothing'}")


def show_episode(file, number, states):
    e = next((x for x in read_steps(file) if x["episode"] == number), None) if file.exists() else None
    if e is None:
        print(f"episode {number} is not there (yet)")
        return
    print(f"episode {number} | program {e['program']} | {'no memory limit' if e['budget_mb'] is None else 'limit %.2f MB' % e['budget_mb']} | "
          f"starting plan {e['start_ms']:.4f} ms | multiplier {e['multiplier']}")
    if states and e["start"]:
        print("   0  START")
        show_state(e["start"])
    for i, s in enumerate(e["steps"], 1):
        chance = "" if s["probability"] is None else f" p={s['probability']:.4f} value={s['value']:.2f}"
        penalty = f" (penalty {s['penalty']:.3f})" if s["penalty"] else ""
        print(f"{i:4d}  {s['action']}{'  (undone)' if s['undone'] else ''}\n        -> {s['time_ms']:.4f} ms, {s['peak_mb']:.2f} MB, "
              f"{'fits' if s['fits'] else 'too big'} | reward {s['reward']:.4f}{penalty}{chance}")
        if states and s["state"]:
            show_state(s["state"])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("--program", type=int)
    a.add_argument("--last", type=int)
    a.add_argument("--episode", type=int)
    a.add_argument("--states", action="store_true")
    a.add_argument("--eval", action="store_true")
    a.add_argument("--parts", type=int, default=20)
    a = a.parse_args()
    files = [f for f in sorted(a.folder.glob("*_episodes.csv")) if ("_eval_" in f.name) == a.eval]
    if not files:
        raise SystemExit(f"no episodes in {a.folder}")
    for f in files:
        name = f.name[:-len("_episodes.csv")]
        print(f"\n== {name}")
        if a.episode is not None:
            show_episode(steps_file(a.folder, name), a.episode, a.states)
            continue
        rows = [r for r in csv.DictReader(open(f, newline="")) if r["undone"]]      # not a line being written
        rows = [r for r in rows if a.program is None or r["program"] == str(a.program)]
        if not rows:
            print("no finished episode saved yet: they are written after each update of the network")
            continue
        if a.last:
            print("episode program  budget steps  reward  time/start  best/start   final MB  fits")
            for r in rows[-a.last:]:
                best = f"{float(r['best_ms']) / float(r['start_ms']):.3f}" if r["best_ms"] else "none"
                print(f"{r['episode']:>7s} {r['program']:>7s} {r['budget_ratio'] or 'none':>7.6s} {r['steps']:>5s} {float(r['reward']):7.1f}  "
                      f"{float(r['final_ms']) / float(r['start_ms']):10.3f}  {best:>10s} {float(r['final_mb']):10.1f}  {'yes' if r['final_fits'] == '1' else 'NO'}")
            continue
        size = max(1, -(-len(rows) // a.parts))
        print(f"{len(rows)} episodes. best/start: time of the fastest program that fits, over the starting plan's (below 1: faster).\n"
              "reward: without the memory penalty. weight: of this penalty. no fit: no program that fits was met. Last columns: share of each action, in %.")
        print(f"{'episodes':>15s} {'reward':>8s} {'penalty':>8s} {'weight':>6s} {'steps':>6s} {'best/start':>10s} {'end fits':>8s} {'no fit':>6s} | " + " ".join(f"{x[:9]:>9s}" for x in ACTIONS) + f" {'undone':>9s}")
        for i in range(0, len(rows), size):
            p = rows[i:i + size]
            total = sum(int(r["steps"]) for r in p)
            share = " ".join(f"{100 * sum(int(r[x]) for r in p) / total:9.1f}" for x in (*ACTIONS, "undone"))
            print(f"{p[0]['episode'] + '-' + p[-1]['episode']:>15s} {mean(float(r['env_reward']) for r in p):8.1f} "
                  f"{mean(float(r['env_reward']) - float(r['reward']) for r in p):8.1f} {mean(float(r['multiplier'] or 0) for r in p):6.2f} {total / len(p):6.1f} "
                  f"{mean(float(r['best_ms']) / float(r['start_ms']) for r in p if r['best_ms']):10.3f} {100 * mean(int(r['final_fits']) for r in p):7.0f}% {100 * mean(not r['best_ms'] for r in p):5.0f}% | {share}")


if __name__ == "__main__":
    main()
