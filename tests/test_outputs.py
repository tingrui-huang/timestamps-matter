"""The shipped responses, scored again, give results/answers/."""
import gzip
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tsworld.conditions import CONDITIONS, MODELS, answers_path  # noqa: E402
from tsworld.score import prediction  # noqa: E402


def test_outputs_match_answers():
    n = 0
    for task in MODELS:
        for model in MODELS[task]:
            for cond in CONDITIONS:
                with gzip.open(ROOT / "outputs" / task / model / (cond + ".jsonl.gz"), "rt", encoding="utf-8") as fh:
                    got = {r["instance_id"]: prediction(r["response"], task) for r in map(json.loads, fh)}
                for a in map(json.loads, open(answers_path(task, model, cond), encoding="utf-8")):
                    if not a.get("read_by_hand"):
                        assert got.get(a["instance_id"]) == a["prediction"], (task, model, cond, a)
                        n += 1
    return n


if __name__ == "__main__":
    print("ok, %d runs" % test_outputs_match_answers())
