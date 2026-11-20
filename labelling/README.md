# Trajectory labels

We read how GLM-5.3-Flash reached its answers by labelling its reasoning
traces with a second model. This folder holds the prompts, the labels and the
agreement check.

```
prompts/        the eight labelling prompts
labels/         first labeller, every run
second/         second labeller, a stratified sample
agreement.py    Table 5: agreement between the two
```

```
python labelling/agreement.py
```

## Prompts

| Prompt | Task | What it does |
|---|---|---|
| P1 | NBA | proposes categories from a sample of runs |
| P2 | NBA | first-pass label of every run: strategy and timestamp handling |
| P3 | NBA | final label of every run: one of four methods |
| P4 | NBA | whether a run states the time between two moments, and uses it |
| G1 | GDELT | writes a short account of each run's decisive method |
| G2 | GDELT | proposes categories from the accounts |
| G3 | GDELT | labels every run: decisive method, timestamp handling, terminal state |
| G4 | GDELT | whether a run says the times or values do not fit, and whether it uses them |

`P2.txt` is the prompt printed in the paper. The labels in `labels/nba_P2.jsonl`
were written with `P2_as_run.txt`, which has the same categories and adds
decision rules and an output format.

`G3.txt` is also the printed text. Three sentences were reworded for print
(two category definitions and one terminal state); the meaning is the same.

P3, P4 and G4 are condition-blind: the labeller does not see which condition a
run belongs to. The prompts use the names `remove` and `shuffle` for NO-TS and
SHUFFLED.

## Labels

One JSON object per line. Every file starts with `condition` (`full`,
`relative`, `no_ts`, `shuffled`) and `instance_id`. The quotes are copied from
the model's trace.

| File | Runs in `labels/` | Runs in `second/` | Used in |
|---|---|---|---|
| `nba_P2.jsonl` | 591 | 40 | clock or order split in Figure 6 |
| `nba_P3.jsonl` | 591 | 40 | Figure 6 |
| `nba_P4.jsonl` | 591 | 40 | Table 3 |
| `gdelt_G3.jsonl` | 632 | 36 | Figure 3 |
| `gdelt_G4.jsonl` | 478 | 36 | Table 6 |

The first labeller is Claude Opus 5 for NBA and Claude Opus 5.5 for GDELT.
The second labeller is Claude Sonnet 5.

Notes:

- The NBA labels cover every run that wrote a final answer. Two of them have
  no valid parsed answer (RELATIVE 80, see `results/README.md`; NO-TS 46 was
  cut off while writing its answer). Figure 6 counts both under Other.
- P3 has one label for a possession chain. Figure 6 splits it by the P2 label
  into clock-based and order-based. For 15 runs P2 gave no possession label,
  and the condition decides: clock under FULL and SHUFFLED, order otherwise.
- The GDELT labels cover 632 of the 640 runs. Eight runs are not labelled:
  FULL 63 and 138; NO-TS 49, 50, 51, 53, 54 and 58.
- In `gdelt_G3.jsonl`, the NO-TS runs were labelled with an earlier version of
  G3 (`prompt_version: v2`); the other three conditions use the printed one.
- In `gdelt_G3.jsonl`, `answered` says whether the run reached a final output.
  Four such runs (FULL 28 and 29, RELATIVE 86, SHUFFLED 65) have no valid
  parsed answer and are scored as incorrect.
- G4 covers FULL, RELATIVE and SHUFFLED. NO-TS has no timestamps to doubt.

## Samples for the second labeller

- P2 and P3: 10 runs per condition.
- P4: the 40 runs of P3.
- G3 and G4: 6 runs per condition and per answered or cut-off run, in FULL,
  RELATIVE and SHUFFLED. G4 uses a separate draw.
