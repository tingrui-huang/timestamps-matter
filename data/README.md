# Data

Both tasks come from TSRBench (Yu et al., 2026), Hugging Face dataset
`umd-zhou-lab/TSRBench`, revision `de20bef327be628cb79fc8f93965ba904470f3fc`.

| Task | Source file | Questions | sha256 |
|---|---|---|---|
| NBA | `reasoning/abductive_reasoning.jsonl` | 150 (all) | `4eb3ef52...f8400f3` |
| GDELT | `reasoning/temporal_relation_reasoning.jsonl` | 160 (all) | `c39f1820...36c774c` |

`fetch.py` checks the full sha256 of each download. The NBA file is used as it
is. The GDELT file gets four fields per row (`instance_id`, `source_task`,
`source_index`, `n_events`) and is saved as `source/tsrbench160.jsonl`; its
sha256 is checked as well. Question `k` of the paper is row `k` of the source
file, counting from 1.

`checksums.json` holds the sha256 of each prompt the models were run on, keyed
by task, condition and question. `build.py` rebuilds the prompts and compares.

`source/` and `built/` are not tracked.
