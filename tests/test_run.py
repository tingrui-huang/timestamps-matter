"""tsworld/run.py against a local stand-in for an OpenAI-compatible server."""
import http.server
import json
import pathlib
import subprocess
import sys
import tempfile
import threading

ROOT = pathlib.Path(__file__).resolve().parents[1]
ANSWER = '{"answer": "B", "confidence": 0.5, "rationale": "r", "evidence_articles": []}'


class Handler(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append(body)
        self.send_response(200)
        if body["stream"]:
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for delta in ({"reasoning_content": "think "}, {"reasoning_content": "more"}, {"content": ANSWER}):
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": delta}]}).encode() + b"\n\n")
            self.wfile.write(b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}], '
                             b'"usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "<think>t</think>\n" + ANSWER},
                                                      "finish_reason": "stop"}]}).encode())

    def log_message(self, *a):
        pass


def run(out, port, *extra):
    return subprocess.run([sys.executable, "-m", "tsworld.run", "--task", "gdelt", "--condition", "full",
                           "--out", str(out), "--backend", "openai", "--model", "m", "--only", "1", "2",
                           "--base-url", "http://127.0.0.1:%d/v1" % port, *extra],
                          cwd=ROOT, capture_output=True, text=True, check=True).stdout


def test_run_and_resume():
    if not (ROOT / "data" / "built" / "gdelt" / "full" / "1.txt").exists():
        print("prompts not built; skipped")
        return
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp)
            run(out / "a", port, "--stream", "--extra-body", '{"thinking": {"type": "enabled"}}')
            rec = json.loads((out / "a" / "gdelt" / "full" / "1.json").read_text(encoding="utf-8"))
            assert rec == {"instance_id": 1, "response": ANSWER, "reasoning": "think more", "finish_reason": "stop",
                           "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}
            sent = Handler.seen[0]
            assert sent["temperature"] == 0.0 and sent["seed"] == 20260823 and sent["max_tokens"] == 22000
            assert sent["thinking"] == {"type": "enabled"} and len(sent["messages"]) == 2
            n = len(Handler.seen)
            assert "skip" in run(out / "a", port, "--stream") and len(Handler.seen) == n   # nothing is sent again
            run(out / "b", port)
            rec = json.loads((out / "b" / "gdelt" / "full" / "2.json").read_text(encoding="utf-8"))
            assert rec["reasoning"] == "t" and rec["response"] == ANSWER
            scored = subprocess.run([sys.executable, "-m", "tsworld.score", "--task", "gdelt", "--condition", "full",
                                     "--responses", str(out / "b" / "gdelt" / "full"), "--out", str(out / "s.jsonl")],
                                    cwd=ROOT, capture_output=True, text=True, check=True).stdout
            assert "answered 2 of 160" in scored
    finally:
        server.shutdown()


if __name__ == "__main__":
    test_run_and_resume()
    print("ok")
