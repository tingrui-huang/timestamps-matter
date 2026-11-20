"""Names of the tasks, conditions and models, and where their files are.

The paper calls the conditions FULL, RELATIVE, NO-TS and SHUFFLED. The NBA
builder writes NO-TS and SHUFFLED to folders named "remove" and "shuffle".
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILT = ROOT / "data" / "built"
ANSWERS = ROOT / "results" / "answers"

CONDITIONS = ["full", "relative", "no_ts", "shuffled"]
LABEL = {"full": "FULL", "relative": "RELATIVE", "no_ts": "NO-TS", "shuffled": "SHUFFLED"}
NBA_FOLDER = {"full": "full", "relative": "relative", "no_ts": "remove", "shuffled": "shuffle"}

N_QUESTIONS = {"nba": 150, "gdelt": 160}
MODELS = {
    "nba": ["glm-5.3-flash", "sonnet-5", "qwen3.6-35b-a3b", "qwen3.5-9b"],
    "gdelt": ["glm-5.3-flash", "sonnet-5", "qwen3.6-35b-a3b"],
}
MODEL_LABEL = {"glm-5.3-flash": "GLM-5.3-Flash", "sonnet-5": "Sonnet-5",
               "qwen3.6-35b-a3b": "Qwen3.6-35B-A3B", "qwen3.5-9b": "Qwen3.5-9B"}


def prompt_dir(task, condition):
    if task == "nba":
        return BUILT / "nba" / "prompts" / NBA_FOLDER[condition]
    return BUILT / "gdelt" / condition


def index_path(task, condition):
    if task == "nba":
        return BUILT / "nba" / "indexes" / (NBA_FOLDER[condition] + ".jsonl")
    return BUILT / "gdelt" / condition / "index.jsonl"


def answers_path(task, model, condition):
    return ANSWERS / task / model / (condition + ".jsonl")
