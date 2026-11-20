"""The built prompts: checksums, and what must not change across conditions."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tsworld" / "interventions"))
from tsworld.conditions import BUILT, CONDITIONS, N_QUESTIONS, index_path  # noqa: E402


def test_derangement_has_no_fixed_point():
    from gdelt import derangement, digest
    for n in range(2, 12):
        for text in ("a", "b", "some question"):
            order = derangement(n, digest(text))
            assert sorted(order) == list(range(n)) and all(order[i] != i for i in range(n))


def test_built_prompts():
    if not BUILT.exists():
        print("prompts not built; skipped")
        return
    subprocess.run([sys.executable, str(ROOT / "data" / "build.py"), "--check-only"], check=True, capture_output=True)
    assert json.loads((BUILT / "nba" / "validation_report.json").read_text(encoding="utf-8"))["status"] == "PASS"
    for task, n in N_QUESTIONS.items():
        gold = []
        for c in CONDITIONS:
            rows = [json.loads(l) for l in open(index_path(task, c), encoding="utf-8") if l.strip()]
            assert [int(r["instance_id"]) for r in rows] == list(range(1, n + 1))
            gold.append([r["gold_answer"] for r in rows])
        assert all(g == gold[0] for g in gold), "the gold answer changes across conditions"


if __name__ == "__main__":
    test_derangement_has_no_fixed_point()
    test_built_prompts()
    print("ok")
