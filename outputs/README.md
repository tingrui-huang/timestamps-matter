# Model outputs

Every model response behind the paper, one file per task, model and condition:
`<task>/<model>/<condition>.jsonl.gz` (gzip, 77 MB unpacked). One line per run:

```
{"instance_id": 3, "response": "{\"answer\": \"D\", ...}", "reasoning": "...", "finish_reason": "stop",
 "usage": {"prompt_tokens": 2931, "completion_tokens": 13029, "total_tokens": 15960}}
```

- `response` is the final output. It is empty when the run was cut off at the
  output limit (`finish_reason: "length"`) before writing an answer.
- `reasoning` is the reasoning trace returned by the API. Sonnet-5 was run
  through the Claude Code CLI, which returns only the final output, so its
  `reasoning`, `finish_reason` and `usage` are `null`.
- The prompts are not included. Rebuild them with `data/fetch.py` and
  `data/build.py`; run `i` of a condition answers prompt `i.txt`.

Scoring every `response` with `tsworld/score.py` gives the files in
`results/answers/`, with one exception described in `results/README.md`
(NBA, GLM-5.3-Flash, RELATIVE, question 80).

One run has no line: GDELT, GLM-5.3-Flash, FULL, question 63. Its API call
failed and it counts as incorrect.

The quotes in `labelling/labels/` are copied from the `reasoning` and
`response` of GLM-5.3-Flash.
