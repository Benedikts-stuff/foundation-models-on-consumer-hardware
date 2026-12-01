#!/usr/bin/env python3
"""Self-check for gateway.py against a fake llama-server (no GPU). Run: python3 test_gateway.py"""
import http.client, json, os, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gateway as gw

seen = []
ANSWERS = iter([])
STREAM_CLOSED = []
FIXES = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path in ("/apply-template", "/completion"):  # close_thinking(): template prefix, then the answer
            FIXES.append((self.path, body))
            cont = body.get("continue_final_message") and "C:" + body["messages"][-1]["reasoning_content"]
            out = {"prompt": cont or globals().get("TPL", "P<think>\n")} if self.path == "/apply-template" else \
                {"content": " Answer: 294 ", "stop_type": "eos", "tokens_predicted": 4}
            out = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        seen.append(body)
        tools = bool(body.get("tools")) and body["messages"][-1]["content"] != gw.REVIEW_PROMPT
        if body.get("stream") and body.get("n_cmpl", 1) > 1:  # streamed attempts, one after another, by index
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for i in range(body["n_cmpl"]):
                    text = next(ANSWERS, "Answer: 7")
                    for ch in ({"delta": {"reasoning_content": "think "}}, {"delta": {"content": text}}, {"delta": {}, "finish_reason": "stop"}):
                        self.wfile.write(f"data: {json.dumps({'choices': [dict(index=i, **ch)]})}\n\n".encode())
                        self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                STREAM_CLOSED.append(True)  # client stopped early (ESC)
            return
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ch in [{"delta": {"content": "hel"}}, {"delta": {"content": "lo"}},
                       {"delta": {}, "finish_reason": "stop"}]:
                self.wfile.write(f"data: {json.dumps({'choices': [dict(index=0, **ch)]}, separators=(',', ':'))}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        n = body.get("n_cmpl", 1)
        choices = [{"index": i, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": next(ANSWERS, "Answer: 7")}} for i in range(n)]
        out = json.dumps({"choices": choices, "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                          "timings": {"predicted_per_second": 50.0}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def call(port, body):
    c = http.client.HTTPConnection("127.0.0.1", port)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.read().decode()


def main():
    up = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    gw.UP_PORT = up.server_address[1]
    gw.ensure_profile = lambda name: gw.state.update(profile=name)
    import tempfile
    gw.VOTE_LOG = os.path.join(tempfile.mkdtemp(), "vote.jsonl")
    gw.EMPTY_LOG = os.path.join(os.path.dirname(gw.VOTE_LOG), "empty.jsonl")
    gw.SINGLE_LOG = os.path.join(os.path.dirname(gw.VOTE_LOG), "single.jsonl")
    front = ThreadingHTTPServer(("127.0.0.1", 0), gw.H)
    threading.Thread(target=front.serve_forever, daemon=True).start()
    port = front.server_address[1]
    q = [{"role": "user", "content": "2+5?"}]

    # final-answer extraction
    assert gw.final_answer("blah\n**Final Answer:** 42.") == "42"
    assert gw.final_answer("so \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert gw.final_answer("x\n[[1, 2], [3, 4]]") == "[[1,2],[3,4]]"

    # rules 1-3: effort default, answer budget on top of thinking budget, no review without tools
    call(port, {"model": "qwen38", "messages": q, "max_tokens": 256})
    b = seen[-1]
    assert b["reasoning_effort"] == "xhigh" and b["reasoning_budget_tokens"] == gw.THINK_BUDGET
    assert b["max_tokens"] == 256 + gw.THINK_BUDGET and len(seen) == 1

    # rule 4: vote, majority wins with one batched request
    seen.clear()
    globals()["ANSWERS"] = iter(["Answer: 7", "Answer: 8", "answer: 7."])
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": q}))
    assert seen[-1]["n_cmpl"] == 3 and len(seen) == 1, seen
    assert r["gateway_vote"]["agreed"] == 2 and r["choices"][0]["message"]["content"] == "Answer: 7"
    assert gw.state["profile"] == "vote"

    # rule 4: disagreement -> one reconciliation request
    seen.clear()
    globals()["ANSWERS"] = iter(["Answer: 1", "Answer: 2", "Answer: 3", "Answer: 2"])
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": q}))
    assert len(seen) == 2 and "Attempt 3" in seen[-1]["messages"][-1]["content"]
    assert r["choices"][0]["message"]["content"] == "Answer: 2"
    v = [json.loads(l) for l in open(gw.VOTE_LOG)]
    assert len(v) == 2 and v[0]["answers"] == ["7", "8", "7"] and v[0]["agreed"] == 2 and not v[0]["reconciled"], v[0]
    assert v[1]["reconciled"] and v[1]["final"] == "2" and v[1]["question"] == "2+5?" and v[1]["rule"] == "reconciled", v[1]

    # rule 5: agent turn without tool calls gets one review pass (streaming), only once per user turn
    seen.clear()
    agent = {"model": "qwen38", "messages": q, "tools": [{"type": "function", "function": {"name": "x"}}], "stream": True}
    out = call(port, agent)
    assert len(seen) == 2 and seen[-1]["messages"][-1]["content"] == gw.REVIEW_PROMPT
    assert out.count("[DONE]") == 1 and out.count('"finish_reason":"stop"') == 1, out
    call(port, agent)
    assert len(seen) == 3, "second end-of-turn for the same user message must not be reviewed again"

    # disagreement with very long attempts: reconciliation sees only each attempt's tail
    seen.clear()
    long = "x" * 50000
    globals()["ANSWERS"] = iter([long + " Answer: 4", long + " Answer: 5", long + " Answer: 6", "Answer: 5"])
    call(port, {"model": "qwen38-vote", "messages": q})
    assert len(seen[-1]["messages"][-1]["content"]) < 3 * gw.RECONCILE_TAIL + 2000, len(seen[-1]["messages"][-1]["content"])

    # reconciliation rejected upstream (e.g. context exceeded): the vote still answers with an attempt
    real_post = gw.post_json
    def flaky(body):
        if body.get("n_cmpl") == 1:
            raise gw.UpstreamError(400, {"error": {"message": "exceeds the available context size"}})
        return real_post(body)
    gw.post_json = flaky
    globals()["ANSWERS"] = iter(["Answer: 4", "Answer: 5", "Answer: 6"])
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": q}))
    assert r["choices"][0]["message"]["content"] == "Answer: 4", r
    gw.post_json = real_post

    # answer cap: lm-eval's max_tokens 32768 becomes ANSWER_CAP + thinking budget; agent turns (tools) keep theirs
    seen.clear()
    call(port, {"model": "qwen38", "messages": q, "max_tokens": 32768})
    assert seen[-1]["max_tokens"] == gw.ANSWER_CAP + gw.THINK_BUDGET, seen[-1]["max_tokens"]

    # client stop strings act on the answer only: not sent upstream (the server would match them in the reasoning),
    # the answer is cut at the first one, and where one sits in the reasoning is logged
    assert gw.first_stop("re-read: Question: x", ["Question:", "</s>"]) == 9 and gw.first_stop(None, ["a"]) == -1
    seen.clear()
    globals()["ANSWERS"] = iter(["Answer: 7\nQuestion: next"])
    r = json.loads(call(port, {"model": "qwen38", "messages": q, "max_tokens": 64, "stop": ["Question:", "</s>"]}))
    assert "stop" not in seen[-1] and r["choices"][0]["message"]["content"] == "Answer: 7\n", (seen[-1], r)
    sl = [json.loads(l) for l in open(gw.SINGLE_LOG)][-1]
    assert sl["final"] == "7" and sl["stop_in_reasoning"] == -1 and sl["question"] == "2+5?", sl
    globals()["ANSWERS"] = iter(["Answer: 7"] * 3)
    call(port, {"model": "qwen38-vote", "messages": q, "stop": "Question:"})
    assert "stop" not in seen[-1] and [json.loads(l) for l in open(gw.VOTE_LOG)][-1]["stop_in_reasoning"] == [-1] * 3

    # -kvu pool guard: 3 attempts must fit the shared vote pool (no max_tokens, or a too large one, is clamped)
    seen.clear()
    globals()["ANSWERS"] = iter(["Answer: 7"] * 3)
    call(port, {"model": "qwen38-vote", "messages": q})
    assert 3 * seen[-1]["max_tokens"] < gw.VOTE_CTX, seen[-1]["max_tokens"]
    globals()["ANSWERS"] = iter(["Answer: 7"] * 3)
    call(port, {"model": "qwen38-vote", "messages": q, "max_tokens": 32768})
    assert seen[-1]["max_tokens"] == gw.ANSWER_CAP + gw.THINK_BUDGET, "the shipped budget must fit without clamping"
    big = [{"role": "user", "content": "y" * 3 * gw.VOTE_CTX}]
    assert '"invalid_request_error"' in call(port, {"model": "qwen38-vote", "messages": big})

    # E4 bug 1: two unfinished attempts must not outvote one finished answer, and no reconciliation is needed
    seen.clear()
    gw.CLOSE_THINKING = False
    globals()["ANSWERS"] = iter(["", "still deriving x^2 + 3", "Answer: 294"])
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": q}))
    assert r["choices"][0]["message"]["content"] == "Answer: 294" and len(seen) == 1, (r, len(seen))
    assert r["gateway_vote"]["rule"] == "single_valid" and not FIXES, r["gateway_vote"]
    gw.CLOSE_THINKING = True

    # close_thinking(): an attempt that ended inside <think> gets its answer from a continuation after </think>
    seen.clear()
    globals()["ANSWERS"] = iter(["", "still deriving x^2 + 3", "Answer: 294"])
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": q}))
    assert r["gateway_vote"]["rule"] == "majority" and r["gateway_vote"]["agreed"] == 2, r["gateway_vote"]
    assert [p for p, _ in FIXES] == ["/apply-template", "/completion"] and len(seen) == 1, FIXES
    assert FIXES[0][1]["reasoning_effort"] == "xhigh" and FIXES[1][1]["prompt"] == "P<think>\nthink\n</think>\n\n", FIXES
    e = [json.loads(l) for l in open(gw.EMPTY_LOG)]
    assert len(e) == 1 and e[0]["mode"] == "vote" and e[0]["fixed_content"] == "Answer: 294" and e[0]["question"] == "2+5?", e
    v = [json.loads(l) for l in open(gw.VOTE_LOG)][-1]
    assert v["answers_raw"][0] == "" and not v["explicit_raw"][0] and v["fixed"] == [0] and v["answers"][0] == "294", v

    # close_thinking() for a block format (Inkling: no <think> in the prompt) asks the server to render the continuation,
    # and also answers an attempt that ran out of max_tokens inside a re-armed thinking block ("length")
    FIXES.clear(); globals()["TPL"] = "I<|end_message|>"
    c = {"finish_reason": "length", "message": {"content": "", "reasoning_content": "think"}}
    assert gw.close_thinking({"messages": q, "reasoning_effort": "high"}, c, "single") and c["message"]["content"] == "Answer: 294"
    a = FIXES[1][1]
    assert [p for p, _ in FIXES] == ["/apply-template", "/apply-template", "/completion"] and FIXES[2][1]["prompt"] == "C:think", FIXES
    assert a["continue_final_message"] == "content" and a["add_generation_prompt"] is False and a["reasoning_effort"] == "high", a
    assert a["messages"][:-1] == q and a["messages"][-1] == {"role": "assistant", "reasoning_content": "think", "content": ""}, a
    del globals()["TPL"]; FIXES.clear()
    assert not gw.close_thinking({"messages": q}, {"finish_reason": "tool_calls", "message": {"content": "", "reasoning_content": "t"}}, "single") and not FIXES

    # E4 bug 2: an empty reconciliation must not overwrite finished answers (falls back to the shortest chain)
    seen.clear()
    globals()["ANSWERS"] = iter(["Answer: 4", "Answer: 5", "Answer: 6", ""])
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": q}))
    assert len(seen) == 2 and r["choices"][0]["message"]["content"] == "Answer: 4", r
    assert r["gateway_vote"]["rule"] == "shortest_valid", r["gateway_vote"]

    # budget forcing message is sent with every chat request (s1)
    assert seen[0].get("reasoning_budget_message") == gw.BUDGET_MESSAGE, seen[0]

    # ESC: two finished attempts agree -> the third is not waited for (outcome unchanged)
    seen.clear()
    globals()["ANSWERS"] = iter(["Answer: 9", "Answer: 9", "Answer: 3"])
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": q}))
    assert r["choices"][0]["message"]["content"] == "Answer: 9" and r["gateway_vote"]["rule"] == "majority", r
    v = [json.loads(l) for l in open(gw.VOTE_LOG)][-1]
    assert v["esc_stopped"] and v["answers"][2] == "", v
    # leftover answer of the cancelled attempt must not leak into the next test
    globals()["ANSWERS"] = iter([])

    # ladder: level 2 turns vote off, halves budget; level 4 tool steps at medium
    gw.state["level_forced"] = 2
    seen.clear()
    call(port, {"model": "qwen38-vote", "messages": q})
    assert "n_cmpl" not in seen[-1] and seen[-1]["reasoning_budget_tokens"] == gw.THINK_BUDGET // 2
    gw.state["level_forced"] = 4
    call(port, {"model": "qwen38", "messages": q + [{"role": "assistant", "content": ""}, {"role": "user", "content": "go"},
                                                   {"role": "tool", "content": "ok", "tool_call_id": "1"}]})
    assert seen[-1]["reasoning_effort"] == "medium"
    # model-card sampling: client temperature/top_p are dropped so the server defaults apply
    seen.clear()
    call(port, {"model": "qwen38", "messages": q, "temperature": 0.0, "top_p": 1.0})
    assert "temperature" not in seen[-1] and "top_p" not in seen[-1], seen[-1]
    # no Deep weights on disk: a huge prompt must stay on Fidelity
    big = {"messages": [{"role": "user", "content": "x" * 400000}]}
    assert not os.path.exists(os.path.join(gw.HERE, gw.CFG["profiles"]["deep"]["model"]))
    assert gw.pick_profile(big, False) == "fidelity"
    print("gateway self-check: all passed")


if __name__ == "__main__":
    main()
