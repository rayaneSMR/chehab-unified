"""The payoff table of a dataset (scripts/payoff_table.py): the lowest peak a rewrite reaches, per program.

The table names each program as scripts/measure_expression_memory.read_dataset does: the name after
the line's last ':', or '<file stem>_<line index>' when the line has none.
"""

from __future__ import annotations

import csv
from pathlib import Path


def budget_amount(budget) -> tuple[float, bool]:
    """(amount, is it memory) of a budget: "64MB" is (64.0, True), "2GB" (2048.0, True), "0.5" (0.5, False)."""
    text = str(budget).strip().upper()
    for unit, mb in (("MB", 1), ("GB", 1024)):
        if text.endswith(unit):
            return float(text[:-2]) * mb, True
    return float(text), False


def min_memory_ratios(csv_path: str, dataset: str) -> dict[str, float]:
    """{expression: M_min / M0} for the programs of the dataset that the table covers without error."""
    names = {}
    path = Path(dataset)
    for i, line in enumerate(path.read_text().splitlines()):
        line = line.strip()
        if line:
            expr, name = line.rsplit(":", 1) if ":" in line else (line, "")
            names[name.strip() or f"{path.stem}_{i}"] = expr.strip()
    out = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("error"):
                continue
            try:
                out[names[row["name"]]] = float(row["mem_small"]) / float(row["mem_0"])
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                pass
    return out
