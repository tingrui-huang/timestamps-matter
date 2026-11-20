"""python -m pytest tests, or python tests/test_score.py"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tsworld.score import prediction  # noqa: E402

NBA = '{"answer": "B", "rationale": "r", "evidence_event_ids": [], "evidence_series_times": []}'
GDELT = '{"answer": "c", "confidence": 0.7, "rationale": "r", "evidence_articles": [1]}'


def test_valid_answers():
    assert prediction(NBA, "nba") == "B"
    assert prediction("Here it is:\n```json\n" + GDELT + "\n```", "gdelt") == "C"


def test_no_answer_is_none():
    assert prediction("", "nba") is None
    assert prediction(None, "gdelt") is None
    assert prediction('The answer is B.', "nba") is None
    assert prediction(NBA[:-10], "nba") is None                      # cut off
    assert prediction(NBA.replace('"B"', '"E"'), "nba") is None      # not an option
    assert prediction(NBA.replace("[]", "+19", 1), "nba") is None    # not valid JSON
    assert prediction(GDELT.replace("0.7", '"high"'), "gdelt") is None


if __name__ == "__main__":
    test_valid_answers()
    test_no_answer_is_none()
    print("ok")
