"""Download the two TSRBench files the paper uses and check them.

  reasoning/abductive_reasoning.jsonl           -> data/source/abductive_reasoning.jsonl  (NBA, 150 questions)
  reasoning/temporal_relation_reasoning.jsonl   -> data/source/tsrbench160.jsonl          (GDELT, 160 questions)

Both come from the Hugging Face dataset umd-zhou-lab/TSRBench at a pinned
revision and are checked against their sha256. The NBA file is used as it is.
The GDELT file gets four bookkeeping fields per row (instance_id, source_task,
source_index, n_events); the result is checked against the sha256 of the file
our prompts were built from.

Standard library only.  Usage:  python data/fetch.py
"""
import hashlib
import json
import pathlib
import re
import urllib.request

REVISION = "de20bef327be628cb79fc8f93965ba904470f3fc"
URL = "https://huggingface.co/datasets/umd-zhou-lab/TSRBench/resolve/%s/reasoning/%s"
OUT = pathlib.Path(__file__).resolve().parent / "source"

NBA = ("abductive_reasoning.jsonl",
       "4eb3ef5269a06e14e1a7a33db0797e5b39d4366a46d052d5561f8eda2f8400f3")
GDELT = ("temporal_relation_reasoning.jsonl",
         "c39f182046e962f8fb022dfa53ccf1d5ea863e1484f692a3e0319976136c774c")
GDELT_PREPARED = ("tsrbench160.jsonl",
                  "356cfdb7f98d2ad6e2ba783d64ebf224724ada1896275b58c0c97ef41461eb2d")


def download(name, want):
    raw = urllib.request.urlopen(URL % (REVISION, name)).read()
    got = hashlib.sha256(raw).hexdigest()
    if got != want:
        raise SystemExit("%s: sha256 %s, expected %s" % (name, got, want))
    print("%s: %d bytes, sha256 ok" % (name, len(raw)))
    return raw


def prepare_gdelt(raw):
    rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    out = []
    for i, r in enumerate(rows):
        n_events = len(set(re.findall(r"\((\d+)\):", r["question"])))
        r = dict(r, instance_id=i + 1, source_task="Temporal Relationship Reasoning",
                 source_index=i, n_events=n_events)
        out.append(json.dumps(r, ensure_ascii=False) + "\r\n")   # the line ending the prompts were built from
    return "".join(out).encode("utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / NBA[0]).write_bytes(download(*NBA))
    prepared = prepare_gdelt(download(*GDELT))
    got = hashlib.sha256(prepared).hexdigest()
    if got != GDELT_PREPARED[1]:
        raise SystemExit("%s: sha256 %s, expected %s" % (GDELT_PREPARED[0], got, GDELT_PREPARED[1]))
    (OUT / GDELT_PREPARED[0]).write_bytes(prepared)
    print("%s: %d rows, sha256 ok" % (GDELT_PREPARED[0], prepared.count(b"\r\n")))


if __name__ == "__main__":
    main()
