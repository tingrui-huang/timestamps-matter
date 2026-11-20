"""Strict scoring of model responses.

A response counts as answered only if it contains a JSON object in the format
the prompt asks for. Anything else (no JSON, a cut-off response, a missing
field) has no answer and is scored as incorrect.

Usage:
  python -m tsworld.score --task nba --condition full \
      --responses outputs/my-model/nba/full --out results/answers/nba/my-model/full.jsonl

--responses is one of:
  a folder written by tsworld/run.py          <instance_id>.json
  a folder of plain response texts            <instance_id>.txt
  a file as shipped in outputs/               <condition>.jsonl or .jsonl.gz
Questions without a response count as unanswered.
"""
import argparse
import gzip
import json
import pathlib

from tsworld.conditions import index_path

VALID = ("A", "B", "C", "D")


def json_candidates(text):
    """Yield every balanced {...} span in text, outermost first, left to right."""
    depth, start, in_str, esc = 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                yield text[start:i + 1]


def extract_json(text):
    """The first JSON object with an "answer" field, or None."""
    for candidate in json_candidates(text):
        try:
            obj = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(obj, dict) and "answer" in obj:
            return obj
    return None


def _answer(obj):
    a = obj.get("answer") if obj else None
    return a.strip().upper() if isinstance(a, str) and a.strip().upper() in VALID else None


def _has_rationale(obj):
    r = obj.get("rationale")
    return isinstance(r, str) and bool(r.strip())


def valid_nba(obj):
    return (_has_rationale(obj)
            and all(isinstance(obj.get(k), list) for k in ("evidence_event_ids", "evidence_series_times")))


def valid_gdelt(obj):
    c = obj.get("confidence")
    return (_has_rationale(obj)
            and isinstance(c, (int, float)) and not isinstance(c, bool) and 0.0 <= float(c) <= 1.0
            and isinstance(obj.get("evidence_articles"), list))


SCHEMA = {"nba": valid_nba, "gdelt": valid_gdelt}


def prediction(text, task):
    """The answer letter of a response, or None if it has no valid answer."""
    obj = extract_json(text or "")
    letter = _answer(obj)
    return letter if letter and SCHEMA[task](obj) else None


def load_gold(task, condition):
    with open(index_path(task, condition), encoding="utf-8") as fh:
        return {int(r["instance_id"]): r["gold_answer"] for r in map(json.loads, filter(str.strip, fh))}


def score(task, condition, responses):
    """responses: {instance_id: text}. One row per question of the task."""
    rows = []
    for i, gold in sorted(load_gold(task, condition).items()):
        pred = prediction(responses.get(i), task)
        rows.append({"instance_id": i, "prediction": pred, "correct": int(pred == gold)})
    return rows


def read_responses(path):
    """{instance_id: final response text}"""
    if path.is_dir():
        out = {int(p.stem): p.read_text(encoding="utf-8", errors="replace")
               for p in path.glob("*.txt") if p.stem.isdigit()}
        out.update({int(p.stem): json.loads(p.read_text(encoding="utf-8"))["response"]
                    for p in path.glob("*.json") if p.stem.isdigit()})
        return out
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return {r["instance_id"]: r["response"] for r in map(json.loads, filter(str.strip, fh))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, choices=sorted(SCHEMA))
    ap.add_argument("--condition", required=True, choices=["full", "relative", "no_ts", "shuffled"])
    ap.add_argument("--responses", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("%s exists; not overwriting" % args.out)
    rows = score(args.task, args.condition, read_responses(args.responses))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    n, k = len(rows), sum(r["correct"] for r in rows)
    print("answered %d of %d, correct %d, accuracy %.3f"
          % (sum(r["prediction"] is not None for r in rows), n, k, k / n))


if __name__ == "__main__":
    main()
