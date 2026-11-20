# Put the World Back: Timestamps Matter in Time Series Reasoning

Code, timestamp interventions and trajectory labels for the paper (NeurIPS 2026
Workshop on Foundation Models for Temporal Systems).

Current benchmarks give models events in order and already matched to the time
series, so high accuracy does not show that a model uses timestamps. We alter
only the timestamps of two TSRBench tasks and look at how the answers are
reached.

| Condition | What changes |
|---|---|
| `FULL` | nothing: the original input |
| `RELATIVE` | each time becomes an offset (NBA: seconds from the target; GDELT: hours since the first record) |
| `NO-TS` | all timestamps are deleted |
| `SHUFFLED` | the series is unchanged; each event gets a time that belongs to another observation |

The events, the numerical values, the question, the options and the gold answer
are the same in every condition.

## Rebuild the prompts

Python 3.10 or later, standard library only.

```
python data/fetch.py     # download the two TSRBench files at a pinned revision, check sha256
python data/build.py     # build all conditions, check 1,240 prompts against the paper's
```

`data/build.py` ends with `all 1240 prompts match the paper's` when the prompts
are byte-identical to the ones the models were run on. The prompts are written
to `data/built/`.

The builders use these internal condition names:

| Paper | NBA (`tsworld/interventions/nba.py`) | GDELT (`tsworld/interventions/gdelt.py`) |
|---|---|---|
| FULL | `full` | `full` |
| RELATIVE | `relative` | `relative` |
| NO-TS | `remove` | `no_ts` |
| SHUFFLED | `shuffle` | `shuffled` |

Both builders also write a few conditions the paper does not report
(`qa_only`, and for NBA `text_only` and `series_only`).

## Reproduce the numbers

```
pip install numpy
python paper/accuracy.py   # Table 1 (NBA) and Table 9 (GDELT), with bootstrap intervals
python paper/methods.py    # the numbers behind Figure 3, Figure 6 and Table 3
python labelling/agreement.py   # Table 5: agreement between the two labelling models
```

The scripts read `results/answers/`, which holds the answer of every model to
every question (`results/README.md`), and `labelling/`, which holds the
labelling prompts and the trajectory labels (`labelling/README.md`). The output of
`paper/accuracy.py` is also kept in `paper/out/`.

## Run and score a model

```
python -m tsworld.run --task gdelt --condition shuffled --out outputs/my-model     --backend openai --base-url http://127.0.0.1:8000/v1 --model <model id>
python -m tsworld.score --task gdelt --condition shuffled     --responses outputs/my-model/gdelt/shuffled --out results/answers/gdelt/my-model/shuffled.jsonl
```

`tsworld/run.py` talks to any OpenAI-compatible endpoint or to the Claude Code
CLI; `python -m tsworld.run -h` and the top of the file give the commands for
the models of the paper. `scripts/slurm/qwen_vllm.slurm` serves a Qwen model
with vLLM on a SLURM cluster and runs one task on it. API keys are read from
an environment variable and are never written to disk.

All runs of the paper use temperature 0, top-p 1, seed 20260823 and an output
limit of 22,000 tokens. Scoring is strict: a
response without a valid JSON answer counts as incorrect.

A new run will not match the paper's outputs word for word. Hosted endpoints
are not deterministic even at temperature 0 with a fixed seed, so the accuracy
of a new run can differ slightly. The paper's own outputs are in `outputs/`.

## Layout

```
data/fetch.py            download and check the source files
data/build.py            build the prompts and check them
data/checksums.json      sha256 of every prompt used in the paper
tsworld/interventions/   the interventions (nba.py, gdelt.py) and the NBA prompt templates
tsworld/run.py           run a model on a condition
tsworld/score.py         strict scoring
scripts/slurm/           an example job for the Qwen models
tests/                   checks of the scorer, the shipped outputs and the built prompts
prompts/                 the two system prompts
results/answers/         one file per task, model and condition
labelling/prompts/       the eight labelling prompts
labelling/labels/        trajectory labels for GLM-5.3-Flash, every run
labelling/second/        the second labeller's labels on a sample
paper/                   one script per group of tables and figures
outputs/                 every model response, with reasoning traces (gzip)
```

## Data

We do not redistribute TSRBench. `data/fetch.py` downloads it from
`umd-zhou-lab/TSRBench` on Hugging Face; see `data/README.md`.

## License

MIT, for the code, the model outputs and the labels. TSRBench is the work of
its authors (Yu et al., 2026) and is not part of this repository.
