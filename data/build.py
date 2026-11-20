"""Build every prompt of the paper and check it against data/checksums.json.

Runs the two builders (tsworld/interventions/nba.py and gdelt.py) on
data/source/, then compares the sha256 of each of the 1,240 prompts the paper
uses (NBA 4 x 150, GDELT 4 x 160) with the prompts the models were run on.

Usage:  python data/fetch.py && python data/build.py
"""
import hashlib
import json
import pathlib
import subprocess
import sys

DATA = pathlib.Path(__file__).resolve().parent
ROOT = DATA.parent
BUILT = DATA / "built"
WHERE = {"nba": BUILT / "nba" / "prompts", "gdelt": BUILT / "gdelt"}


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def check():
    want = json.loads((DATA / "checksums.json").read_text(encoding="utf-8"))
    bad = []
    for key, files in sorted(want.items()):
        task, cond = key.split("/")
        for stem, digest in files.items():
            p = WHERE[task] / cond / (stem + ".txt")
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                bad.append(str(p.relative_to(ROOT)))
        print("%-16s %d prompts" % (key, len(files)))
    if bad:
        raise SystemExit("%d prompts differ from the paper's, e.g. %s" % (len(bad), bad[:3]))
    print("all %d prompts match the paper's" % sum(len(f) for f in want.values()))


if __name__ == "__main__":
    if "--check-only" not in sys.argv:
        run(ROOT / "tsworld" / "interventions" / "nba.py")
        run(ROOT / "tsworld" / "interventions" / "gdelt.py",
            "--src", DATA / "source" / "tsrbench160.jsonl", "--out", BUILT / "gdelt")
    check()
