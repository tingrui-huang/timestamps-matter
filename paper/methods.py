"""The numbers behind Figure 3, Figure 6 and Table 3: what GLM-5.3-Flash did.

Reads labelling/labels/ and results/answers/. Standard library only.

Figure 6 (NBA): the method that decided each run, as a share of the 150 runs
of a condition. A run without a valid parsed answer is counted under Other.

Table 3 (NBA): runs that state the time between two moments, and runs that
use it to keep or rule out an option, as a share of the 150 runs.

Figure 3 (GDELT): the method behind the run's answer letter, as a share of
the labelled runs of a condition, and the accuracy of each cell. For a run
with no final answer the method is the one behind the last option it named,
and the run counts as incorrect.

Also prints the share of GDELT runs that say the listed times or the values at
them do not fit (G4 labels), which Table 6 cites.

Usage:  python paper/methods.py
"""
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tsworld.conditions import CONDITIONS, LABEL, answers_path  # noqa: E402

LABELS = ROOT / "labelling" / "labels"
MODEL = "glm-5.3-flash"

NBA_METHODS = [("change_readout", "Read score change"), ("knowledge_screen", "Basketball knowledge"),
               ("conflict_noticed", "Notices conflict"), ("clock_possession", "Clock + possession"),
               ("order_possession", "Order + possession")]
GDELT_METHODS = [("external_calendar_slot_matching", "Date -> slot"),
                 ("external_direct_chronology", "Date -> order"),
                 ("semantic_value_matching", "Value tone"),
                 ("cameo_lookup_matching", "CAMEO lookup"),
                 ("series_occurrence_search", "Search series"),
                 ("intrinsic_text_temporal_constraints", "Date in summary"),
                 ("positional_alignment_assumption", "List position"),
                 ("unsupported_fallback_pick", "Guess"),
                 ("none", "No leaning")]


def answers(task):
    return {c: {r["instance_id"]: r for r in map(json.loads, open(answers_path(task, MODEL, c), encoding="utf-8"))}
            for c in CONDITIONS}


def labels(name):
    with open(LABELS / (name + ".jsonl"), encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def nba_method(r, first_pass):
    """The P3 method. P3 has one possession chain; P2 tells whether it follows
    the clock or the row order. Where P2 gave no possession label, the
    condition decides: only FULL and SHUFFLED show clock values."""
    if r["method"] != "possession_chain":
        return r["method"]
    first = first_pass.get((r["condition"], r["instance_id"]), "")
    if first.endswith("possession_chain"):
        return "clock_possession" if first.startswith("absolute_clock") else "order_possession"
    return "clock_possession" if r["condition"] in ("full", "shuffled") else "order_possession"


def table(title, columns, rows):
    w = max(12, *(len(c) for c in columns)) + 2
    print("\n" + title)
    print(" " * 10 + "".join(c.rjust(w) for c in columns))
    for name, cells in rows:
        print(name.ljust(10) + "".join(c.rjust(w) for c in cells))


def nba_methods():
    ans = answers("nba")
    used = collections.defaultdict(collections.Counter)
    first_pass = {(r["condition"], r["instance_id"]): r["primary_strategy"] for r in labels("nba_P2")}
    for r in labels("nba_P3"):
        a = ans[r["condition"]][r["instance_id"]]
        if a["prediction"] is not None and not a.get("read_by_hand"):
            used[r["condition"]][nba_method(r, first_pass)] += 1
    rows = []
    for c in CONDITIONS:
        n = [used[c][k] for k, _ in NBA_METHODS]
        n.append(150 - sum(n))
        rows.append((LABEL[c], ["%.0f%% (%d)" % (100 * x / 150, x) for x in n]))
    table("Figure 6. NBA, decisive method, share of 150 runs (count)", [t for _, t in NBA_METHODS] + ["Other"], rows)


def nba_lag():
    n = collections.defaultdict(collections.Counter)
    for r in labels("nba_P4"):
        n[r["condition"]]["computed"] += bool(r["lag_computed"])
        n[r["condition"]]["used"] += bool(r["lag_used"])
    rows = [(LABEL[c], ["%.0f%% (%d)" % (100 * n[c][k] / 150, n[c][k]) for k in ("computed", "used")])
            for c in CONDITIONS]
    table("Table 3. NBA, time between two moments, share of 150 runs (count)", ["Lag computed", "Lag used"], rows)


def gdelt_methods():
    ans = answers("gdelt")
    count, right, total = (collections.defaultdict(collections.Counter) for _ in range(3))
    for r in labels("gdelt_G3"):
        c = r["condition"]
        m = r["decisive_method"] if r["answered"] else (r["leaning_method"] or "none")
        count[c][m] += 1
        right[c][m] += ans[c][r["instance_id"]]["correct"]
        total[c]["n"] += 1
    rows = []
    for c in CONDITIONS:
        cells = []
        for k, _ in GDELT_METHODS:
            m = count[c][k]
            cells.append("%.0f%%" % (100 * m / total[c]["n"]) + (" acc %.0f%%" % (100 * right[c][k] / m) if m else ""))
        rows.append((LABEL[c], cells + ["%d" % total[c]["n"]]))
    table("Figure 3. GDELT, method behind the answer letter, share of labelled runs and accuracy",
          [t for _, t in GDELT_METHODS] + ["runs"], rows)


def gdelt_times_flagged():
    n, flagged = collections.Counter(), collections.Counter()
    for r in labels("gdelt_G4"):
        n[r["condition"]] += 1
        flagged[r["condition"]] += bool(r["values_flagged"] or r["dates_flagged"])
    rows = [(LABEL[c], ["%.0f%% (%d of %d)" % (100 * flagged[c] / n[c], flagged[c], n[c])]) for c in CONDITIONS if n[c]]
    table("GDELT, runs that say the times or the values at them do not fit (G4)", ["Flagged"], rows)


if __name__ == "__main__":
    nba_methods()
    nba_lag()
    gdelt_methods()
    gdelt_times_flagged()
