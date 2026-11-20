# Results

## `answers/<task>/<model>/<condition>.jsonl`

One line per question, in question order:

```
{"instance_id": 1, "prediction": "D", "correct": 1}
```

`prediction` is `null` when the response has no valid answer: the response was
cut off at the output limit, or its JSON was missing or malformed. Such a
question has `correct: 0`. Every accuracy in the paper is computed this way.

Tasks: `nba` (150 questions, 4 models) and `gdelt` (160 questions, 3 models).
Conditions: `full`, `relative`, `no_ts`, `shuffled`.

One line has `"read_by_hand": true` (NBA, GLM-5.3-Flash, RELATIVE, question
80). The response wrote `+19` as a number, which is not valid JSON, so the
parser found no answer. The answer letter is in the response and is correct.
Table 1 counts it as correct; Figure 6 counts it under Other.

The trajectory labels are in `labelling/`.
