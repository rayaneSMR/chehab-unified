"""One episode of the single agent in full detail, from the saved logs (RL/fhe_rl/agent_log.py): the program at the input,
the starting state, every action with its effect and its reward, then the delivered program and what brought the gain.
Only reads files, also while the training runs. Needs nothing but Python.

    python3 scripts/explain_agent_episode.py FOLDER                       the episodes to choose from: the 15 best gains
    python3 scripts/explain_agent_episode.py FOLDER --list last           ... or best, worst, last, reward
    python3 scripts/explain_agent_episode.py FOLDER --episode 812         one episode
    python3 scripts/explain_agent_episode.py FOLDER --best mlp_8_8_x2     the best episode of a program (name or number)
    python3 scripts/explain_agent_episode.py FOLDER --worst rotations     the one with the least gain
      --states       the whole state after each step: every operation, every data in or out of the memory
      --useful       only the steps that change the time or the memory
      --full         expressions and tables without cuts
      --test trained the final tests instead of the training: trained, trained_best_choice, untrained, random
      --program P    for the list: only this program
      --out FILE     also write it to a file"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import lzma
from pathlib import Path
import sys

ACTIONS = ("REWRITE", "DECOMPOSE_KEY", "OFFLOAD", "KEEP", "REORDER", "END")
NAMES = ("rotations", "dot_product_3", "dot_product_5", "lin_reg_4", "dot_product_8", "l2_distance_5", "unnamed_28", "max_4",
         "fc_2layer_4", "mlp_8_8_x2", "dense_16_x4", "dense_16_x8", "dense_32_x2", "dense_32_x4")      # train_agent_small.py,
#        when the job has all its programs; else its programs.txt says
EPS = 1e-4          # ms: times are saved with 4 decimals
lines = []


def say(text=""):
    lines.append(text)
    print(text)


def title(text):
    say(f"\n{'=' * 110}\n{text}\n{'=' * 110}")


def name_of(program):
    return NAMES[int(program)] if str(program).isdigit() and int(program) < len(NAMES) else str(program)


# ------------------------------------------------------------------------------------------- reading

def find_episode(path, number):
    """The episode, its expressions put back ("=" in the file: the same as before)."""
    start = f'{{"episode":{number},'
    try:
        with (gzip if path.suffix == ".gz" else lzma).open(path, "rt", encoding="utf8") as file:
            for line in file:
                if line.startswith(start):
                    e = json.loads(line)
                    last = e["start"] and e["start"]["expression"]
                    for s in e["steps"]:
                        if s["state"]:
                            if s["state"]["expression"] == "=":
                                s["state"]["expression"] = last
                            last = s["state"]["expression"]
                    return e
    except (EOFError, lzma.LZMAError):          # the training is writing the end of the file
        pass
    return None


def gain(row):
    return 1 - float(row["best_ms"]) / float(row["start_ms"]) if row["best_ms"] else -1.0


# ------------------------------------------------------------------------------------------- words

def tree(text):
    """The expression as nested lists."""
    stack, token = [[]], ""
    for c in text + " ":
        if c in "() ":
            if token:
                stack[-1].append(token); token = ""
            if c == "(":
                stack.append([])
            elif c == ")":
                done = stack.pop(); stack[-1].append(done)
        else:
            token += c
    return stack[0][0] if stack[0] else text


def flat(e):
    return e if isinstance(e, str) else "(" + " ".join(map(flat, e)) + ")"


def pretty(e, width=104, indent=0):
    one = flat(e)
    if isinstance(e, str) or len(one) + indent <= width or e[0] == "Vec":
        return [" " * indent + one]
    out = [" " * indent + "(" + (e[0] if isinstance(e[0], str) else "")]
    for x in e[1:]:
        out += pretty(x, width, indent + 2)
    out[-1] += ")"
    return out


def show_expression(text, full):
    rows = pretty(tree(text))
    rows = [r if full or len(r) <= 160 else r[:150] + " ..." for r in rows]
    for r in rows if full else rows[:24]:
        say("    " + r)
    if not full and len(rows) > 24:
        say(f"    ... {len(rows) - 24} more lines, {len(text):,} characters in all (--full shows everything)")


def bar(value, limit, width=20):
    """How full the memory is; '!' beyond the limit."""
    if not limit:
        return ""
    n = round(width * value / limit)
    return "[" + ("#" * min(n, width)).ljust(width, ".") + "]" + "!" * max(0, min(n - width, 10))


def kinds(state):
    """'4 rotate, 2 mul_cc...' and the rotation keys."""
    count, keys = Counter(o[0].split()[0] for o in state["operations"]), sorted({int(o[0].split()[1]) for o in state["operations"] if o[0].startswith("rotate") and " " in o[0]})
    return ", ".join(f"{n} {k}" for k, n in count.most_common()), keys


def difference(a, b):
    """What a rewrite changed in the compiled program."""
    x, y = Counter(o[0] for o in a["operations"]), Counter(o[0] for o in b["operations"])
    gone, new = x - y, y - x
    words = lambda c: ", ".join(f"{n} {k}" for k, n in c.items())
    out = [f"removed: {words(gone)}"] if gone else []
    out += [f"added: {words(new)}"] if new else []
    if not out:
        out = ["the same operations" + (", in another order" if a["operations"] != b["operations"] else "") if abs(a["compute_ms"] - b["compute_ms"]) < EPS else "the same kinds of operations, at other levels"]
    ka, kb = kinds(a)[1], kinds(b)[1]
    if ka != kb:
        out.append(f"rotation keys {ka} -> {kb}")
    return "; ".join(out)


def memory_by_kind(state):
    total = defaultdict(float)
    for data, _, _, _, mb, where in state["intervals"]:
        total[where, data.split()[0]] += 1
    return ", ".join(f"{int(n)} {k} {w}" for (w, k), n in sorted(total.items())) or "no data with a choice"


def show_state(s, limit, full, title_="state"):
    transfer = s["time_ms"] - s["compute_ms"]
    say(f"    {title_}: {s['time_ms']:.4f} ms = {s['compute_ms']:.4f} computation + {transfer:.4f} loading ({s['moved_mb']:.1f} MB) | peak {s['peak_mb']:.2f} MB"
        + (f" of {limit:.2f} {bar(s['peak_mb'], limit)} {'fits' if s['fits'] else 'OVER THE LIMIT'}" if limit else ""))
    say(f"    operations, in the order they run (memory during each{'; a full bar is the limit' if limit else ''}):")
    ops = list(enumerate(zip(s["operations"], s["memory_mb"])))
    for i, ((what, uses), mb) in ops if full else ops[:40]:
        say(f"      {i:4d}  {what:12s} {'uses the results of ' + ', '.join(map(str, uses)) if uses else 'uses inputs only':38.38s} {mb:8.2f} MB {bar(mb, limit)}")
    if not full and len(ops) > 40:
        say(f"      ... {len(ops) - 40} more operations (--full)")
    say("    data between two uses:")
    data = s["intervals"]
    for d, a, b, wraps, mb, where in data if full else data[:40]:
        say(f"      {'KEPT IN' if where == 'in' else 'out    '}  {d:26.26s} {mb:7.2f} MB   from operation {a} to {b}{' of the next run' if wraps else ''}")
    if not full and len(data) > 40:
        say(f"      ... {len(data) - 40} more (--full)")


# ------------------------------------------------------------------------------------------- one episode

def explain(e, a):
    start, limit, steps = e["start"], e["budget_mb"], e["steps"]
    if not start or not steps or not steps[0]["state"]:
        raise SystemExit("this episode was saved without its states")
    states = [start] + [s["state"] for s in steps]
    best = min((k for k, s in enumerate(states) if s["fits"]), key=lambda k: (s_time(states[k]), k), default=None)
    title(f"EPISODE {e['episode']}  |  program {e['program']}: {name_of(e['program'])}  |  "
          + (f"memory limit {limit:.2f} MB" if limit else "no memory limit") + f"  |  {len(steps)} actions"
          + (f"  |  after {e['timesteps']:,} steps of training" if e["timesteps"] else ""))

    say("\n1. THE PROGRAM AT THE INPUT\n")
    show_expression(e["first_expression"], a.full)
    what, keys = kinds(start)
    say(f"\n    compiled: {len(start['operations'])} operations: {what}\n    rotation keys: {keys or 'none'}")

    say("\n2. THE STARTING STATE\n")
    everything = "everything stays in memory" if all(x[5] == "in" for x in start["intervals"]) else "everything leaves the memory between two uses" \
        if all(x[5] == "out" for x in start["intervals"]) else "a part stays in memory"
    say(f"    plan: the compiler's order, {everything} ({memory_by_kind(start)})")
    show_state(start, limit, a.full, "start")

    say("\n3. THE ACTIONS\n")
    say("    p: probability the agent gave to this action (- : not saved in the tests). value: the reward it still expected before acting.")
    say(f"    {'step':>4s} {'time (ms)':>10s} {'peak (MB)':>10s} {'keys':>4s} {'reward':>9s} {'p':>7s} {'value':>7s}   {'effect':24s} action\n    "
        f"{0:4d} {start['time_ms']:10.4f} {start['peak_mb']:10.2f} {len(keys):4d} {'':25s}   start")
    record, change, used, paid, news, hidden = start["time_ms"] if start["fits"] else float("inf"), defaultdict(float), Counter(), defaultdict(float), Counter(), 0
    for k, s in enumerate(steps, 1):
        before, after, kind = states[k - 1], s["state"], ACTIONS[s["choice"][0]]
        d = after["time_ms"] - before["time_ms"]
        same = abs(d) < EPS and before["operations"] == after["operations"] and before["intervals"] == after["intervals"]
        new = after["fits"] and after["time_ms"] < record - EPS
        effect = "FAILED, undone" if s["undone"] else "end" if kind == "END" else "NEW BEST" if new else "no change" if same else \
            "faster" if d < -EPS else "slower" if d > EPS else "same time"
        if not after["fits"]:
            effect += ", OVER" if before["fits"] else ", still over"
        elif not before["fits"]:
            effect += ", fits again"
        if new:
            record = after["time_ms"]; news[kind] += 1
        used[kind] += 1; change[kind] += d; paid[kind] += s["reward"]
        if a.useful and same and kind != "END":
            hidden += 1
            continue
        chance = f"{s['probability']:7.4f} {s['value']:7.2f}" if s["probability"] is not None else f"{'-':>7s} {'-':>7s}"
        say(f"    {k:4d} {after['time_ms']:10.4f} {after['peak_mb']:10.2f} {len(kinds(after)[1]):4d} {s['reward']:+9.3f} {chance}   {effect:24s} {s['action']}")
        notes = []
        if kind in ("REWRITE", "DECOMPOSE_KEY") and not s["undone"] and not same:
            notes.append(difference(before, after))
            notes.append(f"computation {before['compute_ms']:.4f} -> {after['compute_ms']:.4f}, loading {before['time_ms'] - before['compute_ms']:.4f} -> {after['time_ms'] - after['compute_ms']:.4f}")
        if s["penalty"]:
            notes.append(f"memory penalty {s['penalty']:.3f} taken from the reward")
        for note in notes:
            say(f"{'':67s}{note}")
        if a.states:
            show_state(after, limit, a.full, f"after step {k}"); say()
    if hidden:
        say(f"    ({hidden} steps that change nothing are not shown)")

    say("\n4. THE RESULT\n")
    last = states[-1]
    if best is None:
        say("    Nothing that fits was found.")
        return
    b = states[best]
    say(f"    delivered: the state after step {best}, {b['time_ms']:.4f} ms = {b['time_ms'] / start['time_ms']:.3f} x the start"
        + (f" ({start['time_ms'] / b['time_ms']:.2f} times faster)" if best else " (no gain)"))
    part = lambda x: x["time_ms"] - x["compute_ms"]
    say(f"      computation {start['compute_ms']:.4f} -> {b['compute_ms']:.4f} ms | loading {part(start):.4f} -> {part(b):.4f} ms | peak {start['peak_mb']:.2f} -> {b['peak_mb']:.2f} MB"
        f" | rotation keys {keys} -> {kinds(b)[1]}")
    say(f"      program: {'the first one' if b['expression'] == start['expression'] else 'rewritten: ' + difference(start, b)}")
    say(f"    last state: {last['time_ms']:.4f} ms, {'fits' if last['fits'] else 'over the limit'}; actions after the best one: {len(steps) - best}")
    say(f"    total reward: {sum(s['reward'] for s in steps):.3f}")
    say(f"\n    {'action':14s} {'used':>5s} {'new best':>9s} {'change of time':>15s} {'reward':>9s}")
    for kind in ACTIONS:
        if used[kind]:
            say(f"    {kind:14s} {used[kind]:5d} {news[kind]:9d} {change[kind]:+12.4f} ms {paid[kind]:+9.3f}")
    story = []
    for s in steps[:best]:
        kind = ACTIONS[s["choice"][0]]
        if story and story[-1][0] == kind:
            story[-1][1] += 1
        else:
            story.append([kind, 1])
    say("\n    the way to it: " + (" > ".join(k if n == 1 else f"{k} x{n}" for k, n in story) or "nothing: the starting plan was the best"))
    if best:
        say("\n5. THE DELIVERED PROGRAM AND ITS PLAN\n")
        if b["expression"] != start["expression"]:
            show_expression(b["expression"], a.full)
        show_state(b, limit, a.full, "delivered")


def s_time(state):
    return round(state["time_ms"], 4)


# ------------------------------------------------------------------------------------------- choosing

def show_list(rows, how):
    order = {"best": lambda r: -gain(r), "worst": gain, "last": lambda r: -int(r["episode"]), "reward": lambda r: -float(r["reward"])}[how]
    say(f"{'episode':>8s}  {'program':14s} {'limit':>9s} {'steps':>5s} {'start ms':>9s} {'best ms':>9s} {'best/start':>10s} {'end':>5s} {'reward':>8s} | " + " ".join(f"{x[:7]:>7s}" for x in ACTIONS))
    for r in sorted(rows, key=order)[:15]:
        say(f"{r['episode']:>8s}  {name_of(r['program']):14s} {f"{float(r['budget_mb']):.1f} MB" if r['budget_mb'] else 'none':>9s} {r['steps']:>5s} {float(r['start_ms']):9.3f} "
            f"{float(r['best_ms']) if r['best_ms'] else float('nan'):9.3f} {1 - gain(r) if r['best_ms'] else float('nan'):10.3f} {'fits' if r['final_fits'] == '1' else 'OVER':>5s} {float(r['reward']):8.2f} | "
            + " ".join(f"{r[x]:>7s}" for x in ACTIONS))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--list", choices=("best", "worst", "last", "reward"), default="best")
    a.add_argument("--episode", type=int)
    a.add_argument("--best")
    a.add_argument("--worst")
    a.add_argument("--program")
    a.add_argument("--test", choices=("trained", "trained_best_choice", "untrained", "random"))
    for option in ("--states", "--useful", "--full"):
        a.add_argument(option, action="store_true")
    a.add_argument("--out", type=Path)
    a = a.parse_args()
    if (a.folder / "programs.txt").exists():
        global NAMES
        NAMES = tuple((a.folder / "programs.txt").read_text().split())
    end = f"_eval_{a.test}_episodes.csv" if a.test else "_episodes.csv"
    files = [f for f in sorted(a.folder.glob("*" + end)) if a.test or "_eval_" not in f.name]
    if not files:
        raise SystemExit(f"no episodes in {a.folder}" + (f" for the tests '{a.test}': they are saved at the end of the job" if a.test else ""))
    name = files[0].name[:-len("_episodes.csv")]
    rows = [r for r in csv.DictReader(open(files[0], newline="")) if r["undone"]]       # not a line being written
    program = a.best or a.worst or a.program
    if program:
        rows = [r for r in rows if program in (r["program"], name_of(r["program"]))]
        if not rows:
            raise SystemExit(f"no episode of {program}. The programs: " + ", ".join(NAMES))
    if a.best or a.worst:
        a.episode = int(sorted(rows, key=gain)[-1 if a.best else 0]["episode"])
    if a.episode is None:
        say(f"{name}: {len(rows)} episodes, the 15 first by '{a.list}'")
        show_list(rows, a.list)
        say("\nto see one of them: python3 scripts/explain_agent_episode.py " + str(a.folder) + (f" --test {a.test}" if a.test else "") + " --episode NUMBER")
    else:
        path = next((p for p in (a.folder / f"{name}_steps.jsonl.xz", a.folder / f"{name}_steps.jsonl.gz") if p.exists()), None)
        e = path and find_episode(path, a.episode)
        if not e:
            raise SystemExit(f"episode {a.episode} is not there (yet)")
        explain(e, a)
    if a.out:
        a.out.write_text("\n".join(lines) + "\n", encoding="utf8")
        print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:         # ... | head
        sys.stderr.close()
