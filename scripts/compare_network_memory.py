"""Measured peak memory of the networks against the unified model, for Lattigo and HEonGPU.

Reads what the measuring jobs leave under RL/fhe_rl/datasets/memory_validation:
  Lattigo  summary.tsv (peak_ram_MB, else max_rss_MB) and <net>/<net>.json
           (measure_lattigo_memory.sbatch, run by measure_unified_lattigo.sbatch SETS=nets)
  HEonGPU  unified/heongpu/nets/summary.tsv (exact_peak_MB, else sampled_peak_MB),
           nets/<net>/<net>.json and nets/<net>/run_1.log (measure_unified_heongpu.sbatch SETS=nets)

For each network it takes the runs of the latest job that measured it (or of --job), predicts its
peak again from the export with the current model, and prints:
  measured   the highest run (the comparison uses it) and the run-to-run range
  model      the model's peak, the term it happens at, and model / highest - 1
and, for HEonGPU, each setup step of the GPROBE lines against the model's size for it.
A network whose latest job failed is listed with its exit code.

    python3 scripts/compare_network_memory.py
    python3 scripts/compare_network_memory.py --backend heongpu --networks resnet20_relu
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "RL" / "fhe_rl"))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_gpu_probes import probes, setup_steps  # noqa: E402
from unified_memory import MB, PROFILES, WORD, load, peak_memory  # noqa: E402

DATA = ROOT / "RL" / "fhe_rl" / "datasets" / "memory_validation"


def backends(data: Path) -> dict:
    """Where each backend's jobs write: the summary, the folder of one network, the measured
    columns in order of preference."""
    nets = data / "unified" / "heongpu" / "nets"
    return {
        "lattigo": (data / "summary.tsv", lambda net: data / net, ("peak_ram_MB", "max_rss_MB")),
        "heongpu": (nets / "summary.tsv", lambda net: nets / net, ("exact_peak_MB", "sampled_peak_MB")),
    }


def number(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def runs_of(summary: Path, job: str | None) -> dict[str, list[dict]]:
    """Runs per network, from its latest job (or from `job`)."""
    if not summary.exists():
        return {}
    with open(summary, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    by_net: dict[str, list[dict]] = {}
    for row in rows:
        by_net.setdefault(row["network"], []).append(row)
    out = {}
    for net, rs in by_net.items():
        jobs = [r["job"] for r in rs if job is None or r["job"] == job]
        if jobs:
            latest = max(jobs, key=lambda j: int(j) if j.isdigit() else -1)
            out[net] = [r for r in rs if r["job"] == latest]
    return out


def setup_table(log: Path, program: dict, prof, r) -> str:
    """measured/model MB per setup step of the GPROBE setup lines."""
    if not log.exists():
        return ""
    setup, _, end = probes(log.read_text(errors="replace"))
    model = setup_steps(program, prof, r)
    prev, parts = 0, []
    for step, value in setup:
        if step in model:
            parts.append(f"{step} {(value - prev) / MB:.1f}/{WORD * model[step] / MB:.1f}")
        prev = value
    return ", ".join(parts)


def compare(data: Path, backend: str, networks: list[str] | None, job: str | None, rows: list[dict]):
    summary, folder, columns = backends(data)[backend]
    runs = runs_of(summary, job)
    if networks:
        runs = {n: runs[n] for n in networks if n in runs}
    if not runs:
        print(f"== {backend}: no runs in {summary}")
        return
    print(f"== {backend} ({summary})")
    print(f"   {'network':16s} {'job':>9s} {'runs':>4s} {'measured MB':>12s} {'spread':>7s} {'model MB':>10s} {'error':>7s}  peak at")
    for net in sorted(runs):
        rs = runs[net]
        jobid = rs[0]["job"]
        failed = [r for r in rs if r["exit"] != "0"]
        measured = []
        for r in rs:
            if r["exit"] == "0":
                v = next((number(r[c]) for c in columns if number(r.get(c)) is not None), None)
                if v is not None:
                    measured.append(v)
        path = folder(net) / f"{net}.json"
        model = at = None
        if path.exists():
            program = load(path)
            prof = PROFILES[backend]()
            pk = peak_memory(program, prof)
            model = pk.total / MB
            term = next((t for t in program["terms"] if t["id"] == pk.at_term), None)
            at = f"term {pk.at_term} ({term['op'] if term else 'setup'})"
        if not measured:
            why = f"exit {failed[0]['exit']}" if failed else "no peak recorded"
            print(f"   {net:16s} {jobid:>9s} {len(rs):4d} {'failed: ' + why:>20s}"
                  + (f" {model:10.1f}" if model is not None else ""))
            rows.append(dict(backend=backend, network=net, job=jobid, runs=len(rs), measured_MB="", spread="",
                             model_MB=model or "", error="", status=why))
            continue
        high, low = max(measured), min(measured)
        spread = (high - low) / high
        err = model / high - 1 if model is not None else None
        print(f"   {net:16s} {jobid:>9s} {len(measured):4d} {high:12.1f} {spread:6.1%} "
              + (f"{model:10.1f} {err:+7.1%}  {at}" if model is not None else f"{'no export':>10s}"))
        rows.append(dict(backend=backend, network=net, job=jobid, runs=len(measured), measured_MB=high,
                         spread=spread, model_MB=model or "", error=err if err is not None else "", status="ok"))
        if backend == "heongpu" and path.exists():
            table = setup_table(folder(net) / "run_1.log", program, prof, prof.ring(program))
            if table:
                print(f"   {'':16s} setup measured/model MB: {table}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DATA, help="the measurements (default: %(default)s)")
    parser.add_argument("--backend", choices=["heongpu", "lattigo"], help="one backend (default: both)")
    parser.add_argument("--networks", nargs="+", help="only these networks")
    parser.add_argument("--job", help="the runs of this job instead of each network's latest")
    parser.add_argument("--csv", help="write one row per network here")
    args = parser.parse_args()
    rows: list[dict] = []
    for backend in [args.backend] if args.backend else ["heongpu", "lattigo"]:
        compare(args.data, backend, args.networks, args.job, rows)
    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
