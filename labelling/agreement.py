"""Table 5: agreement between the two labelling models.

labels/ holds the first labeller's labels for every run (Claude Opus).
second/ holds the labels of the second labeller (Claude Sonnet 5) for a
stratified sample, written with the same prompt and without seeing the first
labels. This script compares the two on the sample.

Usage:  python labelling/agreement.py        (standard library only)
"""
import collections
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent


def load(folder, name):
    with open(HERE / folder / (name + ".jsonl"), encoding="utf-8") as fh:
        return {(r["condition"], r["instance_id"]): r for r in map(json.loads, filter(str.strip, fh))}


def kappa(pairs):
    """Cohen's kappa."""
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[c] * cb[c] for c in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def figure_method(r):
    """GDELT: the method shown in the figures. The decisive method if the run
    answered, otherwise the method behind the last option it named."""
    return r["decisive_method"] if r["answered"] else r["leaning_method"]


def times_flagged(r):
    return bool(r["values_flagged"] or r["dates_flagged"])


ROWS = [
    ("NBA", "final method (P3)", "nba_P3", lambda r: r["method"]),
    ("NBA", "first-pass method (P2)", "nba_P2", lambda r: r["primary_strategy"]),
    ("NBA", "timestamp handling (P2)", "nba_P2", lambda r: r["timestamp_handling"]),
    ("GDELT", "method in the figures (G3)", "gdelt_G3", figure_method),
    ("GDELT", "timestamp handling (G3)", "gdelt_G3", lambda r: r["timestamp_handling"]),
    ("GDELT", "terminal state (G3)", "gdelt_G3", lambda r: r["terminal_state"]),
    ("NBA", "lag computed (P4)", "nba_P4", lambda r: bool(r["lag_computed"])),
    ("NBA", "lag used (P4)", "nba_P4", lambda r: bool(r["lag_used"])),
    ("GDELT", "times flagged (G4)", "gdelt_G4", times_flagged),
]


def main():
    print("%-6s %-28s %5s %10s %6s" % ("Task", "Label", "Runs", "Agreement", "kappa"))
    for task, label, name, get in ROWS:
        first, second = load("labels", name), load("second", name)
        pairs = [(get(second[k]), get(first[k])) for k in sorted(second)]
        agree = sum(a == b for a, b in pairs)
        print("%-6s %-28s %5d %7d/%d %6.2f" % (task, label, len(pairs), agree, len(pairs), kappa(pairs)))


if __name__ == "__main__":
    main()
