<div align="center">

# Put the World Back: Timestamps Matter in Time Series Reasoning

**Tingrui Huang**\*, **Yuanyuan Deng**\*, **Qingren Yao**, **Joaquin Vanschoren**, **Mykola Pechenizkiy**, **Songgaojun Deng**

Eindhoven University of Technology

<sub>\* Equal contribution</sub>

**[NeurIPS 2026 Workshop on Foundation Models for Temporal Systems](https://nips.cc/virtual/2026/loc/sydney/175054)** · Poster

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-68448b.svg)](https://nips.cc/virtual/2026/loc/sydney/175054)
[![OpenReview](https://img.shields.io/badge/Paper-OpenReview-8c1b13.svg)](https://openreview.net/forum?id=hHRUI5K3rP)
[![arXiv](https://img.shields.io/badge/arXiv-2611.34848-b31b1b.svg?logo=arxiv)](https://arxiv.org/abs/2611.34848)
[![Poster](https://img.shields.io/badge/Poster-PDF-6a4ce2.svg)](assets/poster.pdf)
[![Code](https://img.shields.io/badge/Code-GitHub-181717.svg?logo=github)](https://github.com/tingrui-huang/timestamps-matter)
[![Data](https://img.shields.io/badge/Data-TSRBench%20%F0%9F%A4%97-ffcc4d.svg)](https://huggingface.co/datasets/umd-zhou-lab/TSRBench)
[![Results](https://img.shields.io/badge/Results-answers%20%26%20traces-00b894.svg)](results/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

</div>

---

**TL;DR.** Benchmarks for time series reasoning give a model the events in
order and already matched to the series, so a high score does not show that
the model reads the timestamps. We change **only the timestamps** of two
TSRBench tasks (310 questions), keep everything else fixed, and look at both
the accuracy and how each answer was reached. We treat timestamps as world
indices that make three structures explicit: temporal causal structure, time
semantics, and event-series alignment.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy_dark.svg">
    <img src="assets/accuracy_light.svg" width="92%" alt="Accuracy of each model under the four timestamp conditions on NBA and GDELT">
  </picture>
</p>

## Key findings

- **Timestamps act as order (NBA): wrong timestamps hurt more than missing ones.** For the three larger
  models, deleting the timestamps or making them relative barely moves
  accuracy. Giving each event a time that belongs to another observation
  (`SHUFFLED`) lowers all four models by 7 to 11 points, and every one of these
  drops is significant.
- **Timestamps act as anchors (GDELT): deleting them hurts most.** It costs GLM-5.3-Flash
  39 points (52% to 13%) and Sonnet-5 22.5 points (66% to 43%), and both drops
  are significant.
- **Accuracy alone hides the method.** We label the reasoning traces of
  GLM-5.3-Flash in every condition to see which method decided each answer;
  the labels, the eight labelling prompts and a second labeller's agreement are
  all released in [`labelling/`](labelling/).

## Poster

<p align="center">
  <a href="assets/poster.pdf"><img src="assets/poster.png" width="100%" alt="NeurIPS 2026 workshop poster: Put the World Back: Timestamps Matter in Time Series Reasoning"></a>
  <br>
  <sub>Click the poster for the PDF.</sub>
</p>

## The four conditions

| Condition | What changes |
|---|---|
| `FULL` | nothing: the original input |
| `RELATIVE` | each time becomes an offset (NBA: seconds from the target; GDELT: hours since the first record) |
| `NO-TS` | all timestamps are deleted |
| `SHUFFLED` | the series is unchanged; each event gets a time that belongs to another observation |

The events, the numerical values, the question, the options and the gold
answer are the same in every condition.

## What is released

| | Where | What |
|---|---|---|
| 💻 **Code** | [`tsworld/`](tsworld/), [`data/`](data/) | the interventions, a runner for any OpenAI-compatible endpoint, the strict scorer, and a builder that checks all 1,240 prompts byte for byte |
| 📦 **Data** | [`data/README.md`](data/README.md) | how the prompts are built from TSRBench (pinned revision, sha256 of every source file and prompt) |
| 📊 **Results** | [`results/`](results/), [`outputs/`](outputs/) | the answer of every model to every question, and every full response with its reasoning trace |
| 🏷️ **Labels** | [`labelling/`](labelling/) | trajectory labels, labelling prompts and second-labeller labels |
| 📄 **Paper** | [`paper/`](paper/) | one script per group of tables and figures |

## Quick start

Python 3.10 or later. Building the prompts needs only the standard library.

```bash
git clone https://github.com/tingrui-huang/timestamps-matter.git
cd timestamps-matter

python data/fetch.py   # download the two TSRBench files at a pinned revision, check sha256
python data/build.py   # build every condition; ends with "all 1240 prompts match the paper's"
```

The prompts are written to `data/built/`.

## Reproduce the paper's numbers

```bash
pip install numpy
python paper/accuracy.py        # Table 1 (NBA) and Table 9 (GDELT), with bootstrap intervals
python paper/methods.py         # the numbers behind Figure 3, Figure 6 and Table 3
python labelling/agreement.py   # Table 5: agreement between the two labelling models
```

The scripts read [`results/answers/`](results/) and [`labelling/`](labelling/).
The output of `paper/accuracy.py` is also kept in `paper/out/`, and
`python paper/readme_figure.py` (needs matplotlib) redraws the figure above
from it.

## Run and score your own model

```bash
python -m tsworld.run --task gdelt --condition shuffled --out outputs/my-model \
    --backend openai --base-url http://127.0.0.1:8000/v1 --model <model id>
python -m tsworld.score --task gdelt --condition shuffled \
    --responses outputs/my-model/gdelt/shuffled --out results/answers/gdelt/my-model/shuffled.jsonl
```

`tsworld/run.py` talks to any OpenAI-compatible endpoint or to the Claude Code
CLI; `python -m tsworld.run -h` and the top of the file give the commands for
the models of the paper. `scripts/slurm/qwen_vllm.slurm` serves a Qwen model
with vLLM on a SLURM cluster and runs one task on it. API keys are read from an
environment variable and are never written to disk.

All runs of the paper use temperature 0, top-p 1, seed 20260823 and an output
limit of 22,000 tokens. Scoring is strict: a response without a valid JSON
answer counts as incorrect.

> [!NOTE]
> A new run will not match the paper's outputs word for word. Hosted endpoints
> are not deterministic even at temperature 0 with a fixed seed, so the
> accuracy of a new run can differ slightly. The paper's own outputs are in
> [`outputs/`](outputs/).

<details>
<summary><b>Condition names in the code</b></summary>

| Paper | NBA (`tsworld/interventions/nba.py`) | GDELT (`tsworld/interventions/gdelt.py`) |
|---|---|---|
| FULL | `full` | `full` |
| RELATIVE | `relative` | `relative` |
| NO-TS | `remove` | `no_ts` |
| SHUFFLED | `shuffle` | `shuffled` |

Both builders also write a few conditions the paper does not report
(`qa_only`, and for NBA `text_only` and `series_only`).

</details>

<details>
<summary><b>Repository layout</b></summary>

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
assets/                  the README figure and the poster (PDF and PNG)
```

</details>

## Data

We do not redistribute TSRBench. `data/fetch.py` downloads it from
[`umd-zhou-lab/TSRBench`](https://huggingface.co/datasets/umd-zhou-lab/TSRBench)
on Hugging Face; see [`data/README.md`](data/README.md).

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{huang2026timestamps,
  title     = {Put the World Back: Timestamps Matter in Time Series Reasoning},
  author    = {Huang, Tingrui and Deng, Yuanyuan and Yao, Qingren and
               Vanschoren, Joaquin and Pechenizkiy, Mykola and Deng, Songgaojun},
  booktitle = {NeurIPS 2026 Workshop on Foundation Models for Temporal Systems},
  year      = {2026},
  eprint    = {2611.34848},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url       = {https://arxiv.org/abs/2611.34848}
}
```

## License

MIT, for the code, the model outputs and the labels. TSRBench is the work of
its authors (Yu et al., 2026) and is not part of this repository.
