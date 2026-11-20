"""Tables 1 and 9: accuracy under the four timestamp conditions, with intervals.

Reads results/answers/. Scoring is strict: a question without a valid answer
counts as incorrect.

The intervals are 95% percentile bootstrap intervals over questions. The
question ids are drawn with replacement 20,000 times, and each draw is applied
to every model and every condition of the task. The four conditions are four
versions of the same questions, so the difference from FULL is computed on the
same draws.

Usage:  python paper/accuracy.py         (needs numpy)
Writes paper/out/accuracy.json and paper/out/accuracy_{nba,gdelt}.tex.
"""
import json
import pathlib
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tsworld.conditions import (CONDITIONS, LABEL, MODEL_LABEL, MODELS,  # noqa: E402
                                N_QUESTIONS, answers_path)

B = 20000
SEED = 20260915
OUT = ROOT / "paper" / "out"


def load(task, model, cond):
    rows = [json.loads(l) for l in open(answers_path(task, model, cond), encoding="utf-8") if l.strip()]
    assert [r["instance_id"] for r in rows] == list(range(1, N_QUESTIONS[task] + 1))
    return np.array([r["correct"] for r in rows], dtype=np.int8)


def interval(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def analyse(task):
    n = N_QUESTIONS[task]
    draw = np.random.default_rng(SEED).integers(0, n, size=(B, n))
    res = {}
    for m in MODELS[task]:
        y = {c: load(task, m, c) for c in CONDITIONS}
        boot = {c: y[c][draw].mean(axis=1) for c in CONDITIONS}
        for c in CONDITIONS:
            lo, hi = interval(boot[c])
            cell = {"correct": int(y[c].sum()), "n": n, "accuracy": float(y[c].mean()), "lo": lo, "hi": hi}
            if c != "full":
                dlo, dhi = interval(boot["full"] - boot[c])
                cell["drop_from_full"] = {"delta": float(y["full"].mean() - y[c].mean()), "lo": dlo, "hi": dhi,
                                          "excludes_zero": bool(dlo > 0 or dhi < 0)}
            res["%s/%s" % (m, c)] = cell
    return res


def r3(x):
    """Three decimals, halves rounded up: 0.2375 -> 0.238."""
    return str(Decimal(repr(round(x, 9))).quantize(Decimal("0.001"), ROUND_HALF_UP))


def off(x):
    """0.0267 -> .027"""
    return r3(x)[1:]


def tex(task, res):
    """Rows in the paper's \\cic{shade}{accuracy}{up}{down} cells. The offsets are
    taken from the unrounded bounds; shade runs from 5 (lowest cell) to 70."""
    accs = [v["accuracy"] for v in res.values()]
    lo_a, hi_a = min(accs), max(accs)
    lines = ["     & " + " & ".join(MODEL_LABEL[m] for m in MODELS[task]) + r" \\", r"    \midrule"]
    for c in CONDITIONS:
        cells = []
        for m in MODELS[task]:
            v = res["%s/%s" % (m, c)]
            shade = round(5 + 65 * (v["accuracy"] - lo_a) / (hi_a - lo_a))
            cells.append(r"\cic{%d}{%s}{%s}{%s}" % (shade, r3(v["accuracy"]), off(v["hi"] - v["accuracy"]),
                                                     off(v["accuracy"] - v["lo"])))
        lines.append("    %-8s & " % LABEL[c] + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"resamples": B, "seed": SEED, "method": "percentile bootstrap over questions, paired",
           "scoring": "strict; no valid answer counts as incorrect"}
    for task, table in (("nba", "Table 1"), ("gdelt", "Table 9")):
        res = out[task] = analyse(task)
        print("\n%s  %s, %d questions" % (table, task.upper(), N_QUESTIONS[task]))
        print("%-17s%-10s%9s%8s%18s%30s" % ("model", "condition", "correct", "acc", "95% interval", "drop from FULL"))
        for m in MODELS[task]:
            for c in CONDITIONS:
                v = res["%s/%s" % (m, c)]
                d = v.get("drop_from_full")
                drop = "" if d is None else "%+.3f [%+.3f, %+.3f]%s" % (
                    d["delta"], d["lo"], d["hi"], " *" if d["excludes_zero"] else "")
                print("%-17s%-10s%5d/%d%8s%18s%30s" % (m, LABEL[c], v["correct"], v["n"], r3(v["accuracy"]),
                                                      "[%.3f, %.3f]" % (v["lo"], v["hi"]), drop))
        t = tex(task, res)
        (OUT / ("accuracy_%s.tex" % task)).write_text(t, encoding="utf-8")
        print("\n" + t)
    (OUT / "accuracy.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("* the interval of the drop excludes zero\nwrote %s" % (OUT / "accuracy.json").relative_to(ROOT))


if __name__ == "__main__":
    main()
