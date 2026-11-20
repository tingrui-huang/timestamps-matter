"""Run a model on one condition of one task.

Two backends:

  openai       any OpenAI-compatible /chat/completions endpoint (Z.AI, vLLM, ...)
  claude-cli   the Claude Code CLI, one fresh call per question, tools off

Each question is one stateless request: the task's system prompt, then the
built prompt as the user message. One file is written per question,
<out>/<task>/<condition>/<instance_id>.json, with the response, the reasoning
if the endpoint returns it, the finish reason and the token usage. A question
whose file exists is skipped, so a run can be resumed; a failed call writes no
file. Nothing is ever overwritten.

Examples (the settings of the paper):

  # GLM-5.3-Flash through Z.AI; the key is read from the environment
  python -m tsworld.run --task gdelt --condition shuffled --out outputs/my-glm \\
      --backend openai --base-url https://api.z.ai/api/paas/v4 --api-key-env ZAI_API_KEY \\
      --model glm-5.3-flash --stream \\
      --extra-body '{"thinking": {"type": "enabled", "clear_thinking": false}}'

  # Qwen served locally by vLLM (see scripts/slurm/qwen_vllm.slurm)
  python -m tsworld.run --task nba --condition full --out outputs/my-qwen \\
      --backend openai --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.6-35B-A3B

  # Sonnet-5 through the Claude Code CLI
  python -m tsworld.run --task nba --condition full --out outputs/my-sonnet \\
      --backend claude-cli --model claude-sonnet-5 --jobs 4

Then score it:

  python -m tsworld.score --task nba --condition full \\
      --responses outputs/my-sonnet/nba/full --out results/answers/nba/my-sonnet/full.jsonl
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import subprocess
import urllib.error
import urllib.request

from tsworld.conditions import CONDITIONS, N_QUESTIONS, ROOT, prompt_dir

SYSTEM = {"nba": ROOT / "prompts" / "system_nba.txt", "gdelt": ROOT / "prompts" / "system_gdelt.txt"}
REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")
THINK_TAG = re.compile(r"<think>(.*?)</think>\s*", re.S)


class CallFailed(Exception):
    pass


def payload(args, system, user):
    body = {"model": args.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens,
            "seed": args.seed, "stream": args.stream}
    if args.stream:
        body["stream_options"] = {"include_usage": True}
    body.update(json.loads(args.extra_body) if args.extra_body else {})
    return body


def post(args, body):
    key = os.environ.get(args.api_key_env, "EMPTY") if args.api_key_env else "EMPTY"
    return urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key}, method="POST")


def read_stream(resp):
    """Rebuild one message from the server-sent chunks."""
    content, reasoning, finish, usage = [], [], None, None
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        usage = chunk.get("usage") or usage
        for c in chunk.get("choices") or []:
            d = c.get("delta") or {}
            content.append(d.get("content") or "")
            reasoning.append(next((d[k] for k in REASONING_KEYS if d.get(k)), ""))
            finish = c.get("finish_reason") or finish
    return "".join(content), "".join(reasoning) or None, finish, usage


def call_openai(args, system, user):
    try:
        with urllib.request.urlopen(post(args, payload(args, system, user)), timeout=args.timeout) as resp:
            if args.stream:
                content, reasoning, finish, usage = read_stream(resp)
            else:
                out = json.loads(resp.read().decode("utf-8"))
                msg = out["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning = next((msg[k] for k in REASONING_KEYS if isinstance(msg.get(k), str) and msg[k].strip()), None)
                finish, usage = out["choices"][0].get("finish_reason"), out.get("usage")
    except urllib.error.HTTPError as e:
        raise CallFailed("HTTP %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:300]))
    except Exception as e:  # noqa: BLE001
        raise CallFailed("%s: %s" % (type(e).__name__, e))
    if reasoning is None:   # a server without a reasoning parser leaves the trace in the content
        m = THINK_TAG.search(content)
        if m:
            reasoning, content = m.group(1), THINK_TAG.sub("", content, count=1)
    usage = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
             if isinstance(usage, dict) and k in usage} or None
    return {"response": content, "reasoning": reasoning, "finish_reason": finish, "usage": usage}


def call_claude_cli(args, system_path, user):
    """A fresh CLI call with no tools. The CLI returns only the final output."""
    cmd = ["claude", "-p", "--model", args.model, "--system-prompt-file", str(system_path),
           "--tools", "", "--safe-mode", "--strict-mcp-config"]
    try:
        r = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8", timeout=args.timeout)
    except Exception as e:  # noqa: BLE001
        raise CallFailed("%s: %s" % (type(e).__name__, e))
    if r.returncode != 0 or not r.stdout.strip():
        raise CallFailed("claude exited %s with %d characters" % (r.returncode, len(r.stdout)))
    return {"response": r.stdout, "reasoning": None, "finish_reason": None, "usage": None}


def run_one(args, i, out_dir, system):
    dst = out_dir / ("%d.json" % i)
    if dst.exists():
        return "skip"
    user = (prompt_dir(args.task, args.condition) / ("%d.txt" % i)).read_text(encoding="utf-8")
    try:
        rec = call_openai(args, system, user) if args.backend == "openai" else call_claude_cli(args, SYSTEM[args.task], user)
    except CallFailed as e:
        return "FAIL %s" % e
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(instance_id=i, **rec), ensure_ascii=False), encoding="utf-8")
    tmp.rename(dst)
    return "ok" if rec["response"].strip() else "ok, empty response (%s)" % rec["finish_reason"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", required=True, choices=sorted(N_QUESTIONS))
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--out", required=True, type=pathlib.Path, help="run folder; use a new one for each model")
    ap.add_argument("--backend", required=True, choices=["openai", "claude-cli"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key-env", default=None, help="name of the environment variable that holds the API key")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=22000)
    ap.add_argument("--seed", type=int, default=20260823)
    ap.add_argument("--stream", action="store_true", help="keeps a long generation alive behind a gateway")
    ap.add_argument("--extra-body", default=None, help="JSON object merged into the request body")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--only", type=int, nargs="*", help="instance ids; default is all")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()

    if args.api_key_env and not os.environ.get(args.api_key_env):
        raise SystemExit("environment variable %s is not set" % args.api_key_env)
    if not prompt_dir(args.task, args.condition).exists():
        raise SystemExit("no prompts; run data/fetch.py and data/build.py first")
    system = SYSTEM[args.task].read_text(encoding="utf-8")
    out_dir = args.out / args.task / args.condition
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = args.only or range(1, N_QUESTIONS[args.task] + 1)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for i, status in zip(ids, pool.map(lambda i: run_one(args, i, out_dir, system), ids)):
            print("%4d  %s" % (i, status), flush=True)
    print("%d of %d questions have a file in %s" % (len(list(out_dir.glob("*.json"))), N_QUESTIONS[args.task], out_dir))


if __name__ == "__main__":
    main()
