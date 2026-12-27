"""Every episode, step and state of the single agent (env_agent.py), written while it runs.

    <name>_episodes.csv     one line per episode: program, budget, reward, times, memory, number of each action
    <name>_steps.jsonl.xz   one line per episode, with everything:
        start     the state before the first action
        steps     for each step: the action in words and as (type, first, second), its probability, the value the
                  agent gave to the state, the reward of the environment, the penalty of the multiplier, the
                  reward received, and the state after the action
    A state: expression, operations in their order (with the positions of their operands), memory during each,
    intervals of the plan [data, start, end, in the next run, MB, in or out], time, transfers, peak, fits or not.
    The expression is "=" when it is that of the state before; read_steps puts it back.

Read them with scripts/show_agent_episodes.py. The environments need record_states=True for the states."""
from __future__ import annotations

import csv
import gzip
import json
import lzma
import math
import os
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from .env_agent import ACTIONS

COLUMNS = ("episode", "timesteps", "env", "program", "budget_ratio", "budget_mb", "steps", "reward", "env_reward", "start_ms",
           "final_ms", "best_ms", "final_mb", "final_fits", "multiplier", *ACTIONS, "undone")


def read_steps(path):
    """The episodes of a file of steps, one by one, with every expression."""
    with (gzip if str(path).endswith(".gz") else lzma).open(path, "rt", encoding="utf8") as lines:     # .gz: the first logs
        for line in lines:
            episode = json.loads(line)
            last = episode["start"] and episode["start"]["expression"]
            for step in episode["steps"]:
                if step["state"]:
                    if step["state"]["expression"] == "=":
                        step["state"]["expression"] = last
                    last = step["state"]["expression"]
            yield episode


class EpisodeLog:
    def __init__(self, folder, name: str, programs: list):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.programs = {expr: i for i, expr in enumerate(programs)}
        self._csv = open(folder / f"{name}_episodes.csv", "w", newline="")
        self._path = folder / f"{name}_steps.jsonl.xz"
        self._path.unlink(missing_ok=True)
        self._waiting = []
        self._rows = csv.writer(self._csv)
        self._rows.writerow(COLUMNS)
        self._csv.flush()
        self._current, self._expression, self.episodes = {}, {}, 0

    def step(self, env: int, info: dict, reward: float, done: bool, timesteps: int = 0, probability=None, value=None,
             multiplier=None):
        start, steps = self._current.setdefault(env, (info.get("start_state"), []))
        state = info.get("state")
        if state:
            before = self._expression.get(env, start and start["expression"]) if steps else start and start["expression"]
            self._expression[env] = state["expression"]
            if state["expression"] == before:
                state = {**state, "expression": "="}
        steps.append(dict(action=info["action"], choice=info["choice"], undone=info["undone"], probability=probability, value=value,
                          env_reward=round(info["env_reward"], 5), penalty=round(info["env_reward"] - float(reward), 5),
                          reward=round(float(reward), 5), time_ms=round(info["c_exec"], 4), peak_mb=round(info["constraint_value"], 3),
                          fits=bool(info["is_compliant"]), state=state))
        if not done:
            return
        kinds, last = [ACTIONS[s["choice"][0]] for s in steps], steps[-1]
        program = self.programs.get(info["program"], info["program"])
        ratio, best = info["budget_ratio"], info["best_time_ms"]
        self._rows.writerow([self.episodes, timesteps, env, program, "" if ratio is None else round(ratio, 4),
                             "" if ratio is None else round(info["budget"], 3), len(steps),
                             round(sum(s["reward"] for s in steps), 4), round(sum(s["env_reward"] for s in steps), 4),
                             round(info["start_time_ms"], 4), last["time_ms"], "" if best is None else round(best, 4), last["peak_mb"],
                             int(last["fits"]), "" if multiplier is None else round(multiplier, 5),
                             *(kinds.count(a) for a in ACTIONS), sum(s["undone"] for s in steps)])
        self._waiting.append(json.dumps(dict(
            episode=self.episodes, timesteps=timesteps, env=env, program=program, first_expression=info["program"],
            budget_ratio=ratio, budget_mb=None if ratio is None else info["budget"], multiplier=multiplier,
            start_ms=info["start_time_ms"], start=start, steps=steps), separators=(",", ":")))
        self.episodes += 1
        del self._current[env]

    def flush(self):
        """What is written so far can be read, also while the training runs."""
        self._csv.flush()
        if self._waiting:
            with lzma.open(self._path, "at", preset=1, encoding="utf8") as f:
                f.write("\n".join(self._waiting) + "\n")
            self._waiting = []

    def close(self):
        self.flush()
        self._csv.close()


def memory_gb() -> float:
    """Memory of this process and of all those it started (Linux; nan elsewhere): what the limit of a job counts."""
    parents, used = {}, {}
    try:
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/stat") as f:
                    parents[int(pid)] = int(f.read().rpartition(")")[2].split()[1])
                with open(f"/proc/{pid}/statm") as f:
                    used[int(pid)] = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
            except (OSError, ValueError, IndexError):      # the process has just ended
                continue
    except OSError:
        return float("nan")
    mine, new = {os.getpid()}, True
    while new:
        new = {p for p, parent in parents.items() if parent in mine} - mine
        mine |= new
    return sum(used.get(p, 0) for p in mine) / 2**30


class EpisodeCallback(BaseCallback):
    """Writes the log during PPO's training."""

    def __init__(self, log: EpisodeLog):
        super().__init__()
        self.log = log

    def _on_step(self) -> bool:
        now, multiplier = self.locals, getattr(self.training_env, "lambda_penalty", None)
        for i, info in enumerate(now["infos"]):
            self.log.step(i, info, now["rewards"][i], bool(now["dones"][i]), self.num_timesteps,
                          round(math.exp(float(now["log_probs"][i])), 6), round(float(now["values"][i]), 4), multiplier)
        return True

    def _on_rollout_end(self):
        self.log.flush()
        self.logger.record("time/memory_gb", round(memory_gb(), 2))
