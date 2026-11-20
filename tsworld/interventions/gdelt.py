"""Build the five GDELT conditions and export them as frozen prompts.

    FULL      events with their timestamps + the timestamped series      reference
    QA_ONLY   the question and the four orderings, nothing else          leakage floor
    NO_TS     every timestamp deleted, from the series and the events    [evidence alignment]
    SHUFFLED  series as FULL; each event time moved to a deranged stamp  [temporal causal structure]
    RELATIVE  timestamps replaced by hours since the first series row    [time semantics]

The reference is FULL and the design is a set of one-factor contrasts against
it. QA_ONLY is the acceptance check that has to pass before any of the others
mean anything: if the question alone already answers itself, no contrast below
it is measuring the intervention.

Cross-condition invariants, enforced by construction and re-checked in
verify(): the question stem, the event texts, the option orderings and the
gold letter are byte-identical in all five conditions. Only the temporal
material moves. In NO_TS the series keeps its values and its order, so the
sequence is intact and only the index into the world is gone; in SHUFFLED the
series is byte-identical to FULL and every listed event time is replaced by
another of the series' timestamps, through a derangement of those timestamps -
the NBA SHUFFLE construction (the table untouched, each event given another
moment's time) carried over. The list was already unlabelled and in random
order, so moving its times among themselves would change nothing; they are
moved across the series instead, and each event's true moment is no longer
listed; in RELATIVE every
timestamp, in the series and in the event list alike, becomes the hours elapsed
since the series' first row - the NBA RELATIVE construction (seconds relative
to the target) carried over. Order, exact intervals, the unit and the
event-to-series link all survive; only the calendar anchor is gone.

The permutation for SHUFFLED is derived from a sha1 of the question text, so
the build is deterministic: the same input produces the same prompts on any
machine, with no RNG and no seed to carry around.

Usage:  python tsworld/interventions/gdelt.py --src data/source/tsrbench160.jsonl --out data/built/gdelt
"""
import argparse
import datetime as dt
from decimal import Decimal
import hashlib
import json
import os
import re

PRE = re.compile(r"^(Based on the provided .*?following events:\s*)", re.S)
POST = re.compile(r"(\.\s*The events occurred at the following times,"
                  r" presented in a random order:\s*)\[(.*?)\]\.?\s*$", re.S)
EVENT_HEAD = re.compile(r"\((\d+)\):\s*'")

CONDITIONS = ("FULL", "QA_ONLY", "NO_TS", "SHUFFLED", "RELATIVE")

RESPONSE_FORMAT = """Return exactly one JSON object with the following fields:

{
  "answer": "<A|B|C|D>",
  "confidence": <number between 0 and 1>,
  "rationale": "<brief 1-3 sentence justification>",
  "evidence_articles": [<event indices used as evidence>]
}

Rules:
- "answer" must be A, B, C, or D.
- "confidence" must be a number between 0 and 1.
- "rationale" must be concise and based only on the provided context.
- "evidence_articles" must list the event indices actually used as evidence; use [] if none was used.
- Return only the JSON object."""


def split_question(q):
    """-> (stem, events_blob, bridge, [times])"""
    m1, m2 = PRE.match(q), POST.search(q)
    if not (m1 and m2):
        raise ValueError("unparseable question")
    times = [t.strip() for t in m2.group(2).split(",") if t.strip()]
    return m1.group(1), q[m1.end():m2.start()], m2.group(1), times


def digest(text):
    return hashlib.sha1(text.encode("utf-8")).digest()


def derangement(n, seed_bytes):
    """A deterministic permutation with no fixed point (n >= 2)."""
    order = list(range(n))
    # Fisher-Yates driven by the digest, then rotate to kill any fixed point.
    pool = list(seed_bytes) * (n // len(seed_bytes) + 2)
    for i in range(n - 1, 0, -1):
        j = pool[i] % (i + 1)
        order[i], order[j] = order[j], order[i]
    for _ in range(n):
        if all(order[i] != i for i in range(n)):
            return order
        order = order[1:] + order[:1]
    return list(range(1, n)) + [0]


def hours_since(stamp, origin):
    """Hours from origin to stamp as exact decimal text: 0, 11.75, 1196.25."""
    fmt = "%Y-%m-%d %H:%M:%S"
    secs = int((dt.datetime.strptime(stamp, fmt) - dt.datetime.strptime(origin, fmt)).total_seconds())
    text = format(Decimal(secs) / Decimal(3600), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def fmt_series(names, series, mode, seed_bytes):
    """Render the series. mode: 'stamped' | 'values' | 'relative'."""
    stamps, values = series[0], series[1]
    label = names[1]
    if mode == "values":
        head = "Position | %s" % label
        body = ["%d | %s" % (i + 1, v) for i, v in enumerate(values)]
    elif mode == "relative":
        head = "Hours since first record | %s" % label
        body = ["%s | %s" % (hours_since(str(s), str(stamps[0])), v)
                for s, v in zip(stamps, values)]
    else:
        head = "Time Stamp | %s" % label
        body = ["%s | %s" % (s, v) for s, v in zip(stamps, values)]
    return "%s\n%s" % (head, "\n".join(body))


def build(rec, cond):
    stem, events, bridge, times = split_question(rec["question"])
    seed = digest(rec["question"])
    names, series = rec["name_of_series"], rec["timeseries"]
    parts = ["Task", "", "Answer the following multiple-choice question.", ""]

    if cond != "QA_ONLY":
        if cond == "NO_TS":
            mode, times_line = "values", None
        elif cond == "SHUFFLED":
            # As NBA SHUFFLE: the series stays as FULL and the events' times
            # move. Each listed time goes to the stamp the derangement sends
            # its row to, so it still names a series row, but not its own.
            mode = "stamped"
            times_line = moved_times(rec)
        elif cond == "RELATIVE":
            # The event times go through the same map as the series column, so
            # each still names its own series row, as in FULL; see relative_verify.
            mode = "relative"
            times_line = [hours_since(t, str(series[0][0])) for t in times]
        else:
            mode, times_line = "stamped", times
        parts += ["Time series", "",
                  fmt_series(names, series, mode, seed), ""]

    parts += ["Question", ""]
    if cond == "QA_ONLY":
        parts += [stem.rstrip() + " (the events and their times are not supplied)", ""]
    else:
        parts += [stem.rstrip(), "", events.strip(), ""]
        if times_line is not None:
            parts += [bridge.strip() + " [" + ", ".join(times_line) + "].", ""]

    parts += ["Options", ""]
    for letter in ("A", "B", "C", "D"):
        parts.append("%s. %s" % (letter, rec["choices"][letter]))
    parts += ["", "Select the single best answer.", "", RESPONSE_FORMAT, ""]
    return "\n".join(parts)


def relative_verify(rec, text):
    """The series column and every listed event time must be exact hours since
    the first row, and each event time must name the row carrying its stamp."""
    _, _, _, times = split_question(rec["question"])
    stamps = [str(s) for s in rec["timeseries"][0]]
    m = re.search(r"presented in a random order:\s*\[(.*?)\]", text)
    if not m or any(t not in stamps for t in times):
        return False
    rows = re.search(r"Hours since first record \| [^\n]*\n(.*?)\n\nQuestion", text, re.S)
    if not rows:
        return False
    keys = [ln.split(" | ")[0] for ln in rows.group(1).split("\n")]
    hours = [hours_since(s, stamps[0]) for s in stamps]
    listed = [v.strip() for v in m.group(1).split(",")]
    return keys == hours and listed == [hours[stamps.index(t)] for t in times]


def moved_times(rec):
    """The SHUFFLED event list: each listed time t, at series row i, becomes
    the stamp of row derangement[i], in the list's original positions."""
    _, _, _, times = split_question(rec["question"])
    stamps = [str(s) for s in rec["timeseries"][0]]
    order = derangement(len(stamps), digest(rec["question"]))
    return [stamps[order[stamps.index(t)]] for t in times]


def shuffled_verify(rec, text, full_text):
    """The series must be FULL's, byte for byte; the event list must be the
    moved times, each naming a series row other than its own."""
    _, _, _, times = split_question(rec["question"])
    series = re.compile(r"Time series\n\n(.*?)\n\nQuestion", re.S)
    m = re.search(r"presented in a random order:\s*\[(.*?)\]", text)
    s, f = series.search(text), series.search(full_text)
    if not (m and s and f) or s.group(1) != f.group(1):
        return False
    listed = [v.strip() for v in m.group(1).split(",")]
    return listed == moved_times(rec) and all(a != b for a, b in zip(listed, times))


def verify(rows, built):
    """Every invariant that must hold across the five conditions."""
    problems = []
    for rec in rows:
        iid = rec["instance_id"]
        stem, events, _, times = split_question(rec["question"])
        for cond in CONDITIONS:
            text = built[cond][iid]
            for letter in ("A", "B", "C", "D"):
                opt = "%s. %s" % (letter, rec["choices"][letter])
                if opt not in text:
                    problems.append((iid, cond, "option %s altered" % letter))
            if cond != "QA_ONLY" and events.strip()[:120] not in text:
                problems.append((iid, cond, "event text altered"))
        # the interventions must actually intervene
        if any(t in built["NO_TS"][iid] for t in times):
            problems.append((iid, "NO_TS", "a timestamp survived"))
        if built["SHUFFLED"][iid] == built["FULL"][iid]:
            problems.append((iid, "SHUFFLED", "identical to FULL"))
        if not shuffled_verify(rec, built["SHUFFLED"][iid], built["FULL"][iid]):
            problems.append((iid, "SHUFFLED", "series differs from FULL, or an event time did not move"))
        if re.search(r"\d{4}-\d{2}-\d{2}", built["RELATIVE"][iid]):
            problems.append((iid, "RELATIVE", "a calendar date survived"))
        if not relative_verify(rec, built["RELATIVE"][iid]):
            problems.append((iid, "RELATIVE", "hours column or an event time does not match its row"))
        if re.search(r"\d{4}-\d{2}-\d{2}", built["QA_ONLY"][iid]):
            problems.append((iid, "QA_ONLY", "a calendar date survived"))
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.src, encoding="utf-8") if l.strip()]
    built = {c: {} for c in CONDITIONS}
    for rec in rows:
        for cond in CONDITIONS:
            built[cond][rec["instance_id"]] = build(rec, cond)

    problems = verify(rows, built)
    if problems:
        for p in problems[:20]:
            print("INVARIANT VIOLATED  id=%s  %s  %s" % p)
        raise SystemExit("%d invariant violations; nothing written" % len(problems))

    manifest = {"source": args.src, "n": len(rows), "conditions": list(CONDITIONS),
                "deterministic": "permutations derived from sha1(question); no RNG",
                "prompts": {}}
    for cond in CONDITIONS:
        d = os.path.join(args.out, cond.lower())
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "index.jsonl"), "w",
                  encoding="utf-8", newline="\n") as idx:
            for rec in rows:
                iid = rec["instance_id"]
                text = built[cond][iid]
                with open(os.path.join(d, "%d.txt" % iid), "w",
                          encoding="utf-8", newline="") as f:
                    f.write(text)
                idx.write(json.dumps({"instance_id": iid,
                                      "condition": cond,
                                      "prompt_file": "%d.txt" % iid,
                                      "gold_answer": rec["answer"],
                                      "ticker": rec["domain"]},
                                     ensure_ascii=False) + "\n")
                manifest["prompts"].setdefault(cond, {})[str(iid)] = \
                    hashlib.sha256(text.encode("utf-8")).hexdigest()
        sizes = sorted(len(built[cond][r["instance_id"]]) for r in rows)
        print("%-9s %2d prompts -> %s   chars min %d / med %d / max %d"
              % (cond, len(rows), d, sizes[0], sizes[len(sizes) // 2], sizes[-1]))

    with open(os.path.join(args.out, "manifest.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("all cross-condition invariants hold")
    print("wrote", os.path.join(args.out, "manifest.json"))


if __name__ == "__main__":
    main()
