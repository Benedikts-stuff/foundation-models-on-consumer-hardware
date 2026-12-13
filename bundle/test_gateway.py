#!/usr/bin/env python3
"""Self-check for gateway.py against a fake llama-server (no GPU).

Run: python3 test_gateway.py   (or: python3 -m pytest bundle/test_gateway.py)
The scenarios run in order against one gateway instance and share its session state.
"""
from __future__ import annotations

import http.client
import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import gateway as gw

seen: List[Dict[str, Any]] = []       # chat request bodies the fake server received, in order
ANSWERS = iter([])                    # answer texts the fake server returns next (default "Answer: 7")
STREAM_CLOSED: List[bool] = []        # set when the gateway closed a streamed vote early (ESC)
FIXES: List[Tuple[str, Dict[str, Any]]] = []  # close_thinking() requests: (path, body)
TEMPLATE_PREFIX: Optional[str] = None  # /apply-template answer; None = Qwen3.8's "P<think>\n"
Q = [{"role": "user", "content": "2+5?"}]


def set_answers(*texts: str) -> None:
    """Answer texts the fake server hands out next, one per attempt."""
    global ANSWERS
    ANSWERS = iter(texts)


def set_template_prefix(prefix: Optional[str]) -> None:
    """Prompt the fake /apply-template returns (None: a prompt that ends in an open <think>)."""
    global TEMPLATE_PREFIX
    TEMPLATE_PREFIX = prefix


def _reply(handler: BaseHTTPRequestHandler, status: int, ctype: str, data: bytes) -> None:
    """Send a complete response with a Content-Length."""
    handler.send_response(status)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


class Fake(BaseHTTPRequestHandler):
    """Stands in for llama-server: chat completions (plain, streamed, batched), /apply-template and /completion."""

    def log_message(self, *a: Any) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path in ("/apply-template", "/completion"):  # close_thinking(): template prefix, then the answer
            FIXES.append((self.path, body))
            cont = body.get("continue_final_message") and "C:" + body["messages"][-1]["reasoning_content"]
            out = {"prompt": cont or TEMPLATE_PREFIX or "P<think>\n"} if self.path == "/apply-template" else \
                {"content": " Answer: 294 ", "stop_type": "eos", "tokens_predicted": 4}
            return _reply(self, 200, "application/json", json.dumps(out).encode())
        seen.append(body)
        if body.get("stream") and body.get("n_cmpl", 1) > 1:  # streamed attempts, one after another, by index
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for i in range(body["n_cmpl"]):
                    text = next(ANSWERS, "Answer: 7")
                    for ch in ({"delta": {"reasoning_content": "think "}}, {"delta": {"content": text}},
                               {"delta": {}, "finish_reason": "stop"}):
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
        _reply(self, 200, "application/json", out)


def call(port: int, body: Dict[str, Any]) -> str:
    """POST a chat request to the gateway and return the response text."""
    c = http.client.HTTPConnection("127.0.0.1", port)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.read().decode()


def request(port: int, method: str, path: str, body: Any = None) -> Tuple[int, str]:
    """Any request to the gateway; returns (status, response text)."""
    c = http.client.HTTPConnection("127.0.0.1", port)
    c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read().decode()


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """All records of a JSONL log."""
    with open(path) as f:
        return [json.loads(line) for line in f]


def start() -> int:
    """Start the fake llama-server and the gateway (logs in a temp dir, profile switches stubbed); returns its port."""
    up = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    gw.UP_PORT = up.server_address[1]
    gw.ensure_profile = lambda name: gw.state.update(profile=name)
    gw.VOTE_LOG = os.path.join(tempfile.mkdtemp(), "vote.jsonl")
    gw.EMPTY_LOG = os.path.join(os.path.dirname(gw.VOTE_LOG), "empty.jsonl")
    gw.SINGLE_LOG = os.path.join(os.path.dirname(gw.VOTE_LOG), "single.jsonl")
    front = ThreadingHTTPServer(("127.0.0.1", 0), gw.H)
    threading.Thread(target=front.serve_forever, daemon=True).start()
    return front.server_address[1]


def check_final_answer_extraction() -> None:
    """\\boxed{} and 'Answer:' lines are explicit answers; otherwise the last line, normalised."""
    assert gw.final_answer("blah\n**Final Answer:** 42.") == "42"
    assert gw.final_answer("so \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert gw.final_answer("x\n[[1, 2], [3, 4]]") == "[[1,2],[3,4]]"
    # digits that are not decimal (superscripts, circled numbers) must not crash the integer normalisation
    assert gw.extract("Answer: 2²") == ("2²", True) and gw.final_answer("\\boxed{10³}") == "10³"
    assert gw.final_answer("Answer: ٠٧٠") == "70"  # decimal digits of any script still compare as integers


def check_request_shaping(port: int) -> None:
    """Rules 1-3: effort default, answer budget on top of thinking budget, no review without tools."""
    call(port, {"model": "qwen38", "messages": Q, "max_tokens": 256})
    b = seen[-1]
    assert b["reasoning_effort"] == "xhigh" and b["reasoning_budget_tokens"] == gw.THINK_BUDGET
    assert b["max_tokens"] == 256 + gw.THINK_BUDGET and len(seen) == 1


def check_vote_majority_and_reconciliation(port: int) -> None:
    """Rule 4: a majority wins with one batched request; a disagreement costs one reconciliation request."""
    seen.clear()
    set_answers("Answer: 7", "Answer: 8", "answer: 7.")
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": Q}))
    assert seen[-1]["n_cmpl"] == 3 and len(seen) == 1, seen
    assert r["gateway_vote"]["agreed"] == 2 and r["choices"][0]["message"]["content"] == "Answer: 7"
    assert gw.state["profile"] == "vote"

    seen.clear()
    set_answers("Answer: 1", "Answer: 2", "Answer: 3", "Answer: 2")
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": Q}))
    assert len(seen) == 2 and "Attempt 3" in seen[-1]["messages"][-1]["content"]
    assert r["choices"][0]["message"]["content"] == "Answer: 2"
    v = read_jsonl(gw.VOTE_LOG)
    assert len(v) == 2 and v[0]["answers"] == ["7", "8", "7"] and v[0]["agreed"] == 2 and not v[0]["reconciled"], v[0]
    assert v[1]["reconciled"] and v[1]["final"] == "2" and v[1]["question"] == "2+5?" and v[1]["rule"] == "reconciled", v[1]


def check_review_streaming(port: int) -> None:
    """Rule 5: an agent turn without tool calls gets one review pass (streaming), only once per user turn."""
    seen.clear()
    agent = {"model": "qwen38", "messages": Q, "tools": [{"type": "function", "function": {"name": "x"}}], "stream": True}
    out = call(port, agent)
    assert len(seen) == 2 and seen[-1]["messages"][-1]["content"] == gw.REVIEW_PROMPT
    assert out.count("[DONE]") == 1 and out.count('"finish_reason":"stop"') == 1, out
    call(port, agent)
    assert len(seen) == 3, "second end-of-turn for the same user message must not be reviewed again"


def check_reconciliation_limits(port: int) -> None:
    """The reconciliation request sees only each attempt's tail, and a rejected one still yields an answer."""
    seen.clear()
    long = "x" * 50000
    set_answers(long + " Answer: 4", long + " Answer: 5", long + " Answer: 6", "Answer: 5")
    call(port, {"model": "qwen38-vote", "messages": Q})
    assert len(seen[-1]["messages"][-1]["content"]) < 3 * gw.RECONCILE_TAIL + 2000, len(seen[-1]["messages"][-1]["content"])

    # reconciliation rejected upstream (e.g. context exceeded): the vote still answers with an attempt
    real_post = gw.post_json

    def flaky(body: Dict[str, Any]) -> Dict[str, Any]:
        if body.get("n_cmpl") == 1:
            raise gw.UpstreamError(400, {"error": {"message": "exceeds the available context size"}})
        return real_post(body)

    gw.post_json = flaky
    set_answers("Answer: 4", "Answer: 5", "Answer: 6")
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": Q}))
    assert r["choices"][0]["message"]["content"] == "Answer: 4", r
    gw.post_json = real_post


def check_answer_cap(port: int) -> None:
    """lm-eval's max_tokens 32768 becomes ANSWER_CAP + thinking budget; agent turns (tools) keep theirs."""
    seen.clear()
    call(port, {"model": "qwen38", "messages": Q, "max_tokens": 32768})
    assert seen[-1]["max_tokens"] == gw.ANSWER_CAP + gw.THINK_BUDGET, seen[-1]["max_tokens"]


def check_stop_strings_answer_only(port: int) -> None:
    """Client stop strings act on the answer only: not sent upstream (the server would match them in the reasoning),
    the answer is cut at the first one, and where one sits in the reasoning is logged."""
    assert gw.first_stop("re-read: Question: x", ["Question:", "</s>"]) == 9 and gw.first_stop(None, ["a"]) == -1
    seen.clear()
    set_answers("Answer: 7\nQuestion: next")
    r = json.loads(call(port, {"model": "qwen38", "messages": Q, "max_tokens": 64, "stop": ["Question:", "</s>"]}))
    assert "stop" not in seen[-1] and r["choices"][0]["message"]["content"] == "Answer: 7\n", (seen[-1], r)
    sl = read_jsonl(gw.SINGLE_LOG)[-1]
    assert sl["final"] == "7" and sl["stop_in_reasoning"] == -1 and sl["question"] == "2+5?", sl
    set_answers(*["Answer: 7"] * 3)
    call(port, {"model": "qwen38-vote", "messages": Q, "stop": "Question:"})
    assert "stop" not in seen[-1] and read_jsonl(gw.VOTE_LOG)[-1]["stop_in_reasoning"] == [-1] * 3


def check_vote_pool_guard(port: int) -> None:
    """-kvu pool guard: 3 attempts must fit the shared vote pool (no max_tokens, or a too large one, is clamped)."""
    seen.clear()
    set_answers(*["Answer: 7"] * 3)
    call(port, {"model": "qwen38-vote", "messages": Q})
    assert 3 * seen[-1]["max_tokens"] < gw.VOTE_CTX, seen[-1]["max_tokens"]
    set_answers(*["Answer: 7"] * 3)
    call(port, {"model": "qwen38-vote", "messages": Q, "max_tokens": 32768})
    assert seen[-1]["max_tokens"] == gw.ANSWER_CAP + gw.THINK_BUDGET, "the shipped budget must fit without clamping"
    big = [{"role": "user", "content": "y" * 3 * gw.VOTE_CTX}]
    assert '"invalid_request_error"' in call(port, {"model": "qwen38-vote", "messages": big})


def check_unfinished_attempts(port: int) -> None:
    """E4 bug 1: two unfinished attempts must not outvote one finished answer, and no reconciliation is needed."""
    seen.clear()
    gw.CLOSE_THINKING = False
    set_answers("", "still deriving x^2 + 3", "Answer: 294")
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": Q}))
    assert r["choices"][0]["message"]["content"] == "Answer: 294" and len(seen) == 1, (r, len(seen))
    assert r["gateway_vote"]["rule"] == "single_valid" and not FIXES, r["gateway_vote"]
    gw.CLOSE_THINKING = True


def check_close_thinking(port: int) -> None:
    """close_thinking(): an attempt that ended inside <think> gets its answer from a continuation after </think>;
    for a block format (Inkling) the server renders the continuation, also after a re-armed block ("length")."""
    seen.clear()
    set_answers("", "still deriving x^2 + 3", "Answer: 294")
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": Q}))
    assert r["gateway_vote"]["rule"] == "majority" and r["gateway_vote"]["agreed"] == 2, r["gateway_vote"]
    assert [p for p, _ in FIXES] == ["/apply-template", "/completion"] and len(seen) == 1, FIXES
    assert FIXES[0][1]["reasoning_effort"] == "xhigh" and FIXES[1][1]["prompt"] == "P<think>\nthink\n</think>\n\n", FIXES
    e = read_jsonl(gw.EMPTY_LOG)
    assert len(e) == 1 and e[0]["mode"] == "vote" and e[0]["fixed_content"] == "Answer: 294" and e[0]["question"] == "2+5?", e
    v = read_jsonl(gw.VOTE_LOG)[-1]
    assert v["answers_raw"][0] == "" and not v["explicit_raw"][0] and v["fixed"] == [0] and v["answers"][0] == "294", v

    FIXES.clear()
    set_template_prefix("I<|end_message|>")
    c = {"finish_reason": "length", "message": {"content": "", "reasoning_content": "think"}}
    assert gw.close_thinking({"messages": Q, "reasoning_effort": "high"}, c, "single") and c["message"]["content"] == "Answer: 294"
    a = FIXES[1][1]
    assert [p for p, _ in FIXES] == ["/apply-template", "/apply-template", "/completion"] and FIXES[2][1]["prompt"] == "C:think", FIXES
    assert a["continue_final_message"] == "content" and a["add_generation_prompt"] is False and a["reasoning_effort"] == "high", a
    assert a["messages"][:-1] == Q and a["messages"][-1] == {"role": "assistant", "reasoning_content": "think", "content": ""}, a
    set_template_prefix(None)
    FIXES.clear()
    assert not gw.close_thinking({"messages": Q}, {"finish_reason": "tool_calls", "message": {"content": "", "reasoning_content": "t"}}, "single") and not FIXES


def check_empty_reconciliation(port: int) -> None:
    """E4 bug 2: an empty reconciliation must not overwrite finished answers (falls back to the shortest chain).
    Also: the budget forcing message is sent with every chat request (s1)."""
    seen.clear()
    set_answers("Answer: 4", "Answer: 5", "Answer: 6", "")
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": Q}))
    assert len(seen) == 2 and r["choices"][0]["message"]["content"] == "Answer: 4", r
    assert r["gateway_vote"]["rule"] == "shortest_valid", r["gateway_vote"]
    assert seen[0].get("reasoning_budget_message") == gw.BUDGET_MESSAGE, seen[0]


def check_early_stopped_vote(port: int) -> None:
    """ESC: two finished attempts agree -> the third is not waited for (outcome unchanged)."""
    seen.clear()
    set_answers("Answer: 9", "Answer: 9", "Answer: 3")
    r = json.loads(call(port, {"model": "qwen38-vote", "messages": Q}))
    assert r["choices"][0]["message"]["content"] == "Answer: 9" and r["gateway_vote"]["rule"] == "majority", r
    v = read_jsonl(gw.VOTE_LOG)[-1]
    assert v["esc_stopped"] and v["answers"][2] == "", v
    set_answers()  # leftover answer of the cancelled attempt must not leak into the next test


def check_ladder_sampling_profiles(port: int) -> None:
    """Ladder: level 2 turns vote off and halves the budget, level 4 runs tool steps at medium. Model-card sampling:
    client temperature/top_p are dropped. Without Deep weights a huge prompt stays on Fidelity."""
    gw.state["level_forced"] = 2
    seen.clear()
    call(port, {"model": "qwen38-vote", "messages": Q})
    assert "n_cmpl" not in seen[-1] and seen[-1]["reasoning_budget_tokens"] == gw.THINK_BUDGET // 2
    gw.state["level_forced"] = 4
    call(port, {"model": "qwen38", "messages": Q + [{"role": "assistant", "content": ""}, {"role": "user", "content": "go"},
                                                   {"role": "tool", "content": "ok", "tool_call_id": "1"}]})
    assert seen[-1]["reasoning_effort"] == "medium"
    seen.clear()
    call(port, {"model": "qwen38", "messages": Q, "temperature": 0.0, "top_p": 1.0})
    assert "temperature" not in seen[-1] and "top_p" not in seen[-1], seen[-1]
    big = {"messages": [{"role": "user", "content": "x" * 400000}]}
    assert not os.path.exists(os.path.join(gw.HERE, gw.CFG["profiles"]["deep"]["model"]))
    assert gw.pick_profile(big, False) == "fidelity"


def check_operator_endpoints(port: int) -> None:
    """GET /gateway/status and /v1/models; POST /gateway/level and /gateway/suite (the suite shrinks the budget)."""
    st, body = request(port, "POST", "/gateway/level", {"level": None})
    assert st == 200 and json.loads(body) == {"level": 1}, body
    st, body = request(port, "GET", "/gateway/status")
    s = json.loads(body)
    assert st == 200 and "reviewed" not in s and s["level"] == 1 and s["think_budget"] == gw.THINK_BUDGET, s
    st, body = request(port, "GET", "/v1/models")
    assert [m["id"] for m in json.loads(body)["data"]] == ["qwen38", "qwen38-vote"], body
    st, body = request(port, "POST", "/gateway/suite", {"questions": 10, "share_min": 30})
    assert json.loads(body) == {"questions": 10, "share_min": 30.0} and gw.state["done"] == 0, body
    expected = max(1024, min(gw.THINK_BUDGET, int(30 * 60 / 10 * gw.state["tok_s"] * 0.85)))
    seen.clear()
    call(port, {"model": "qwen38", "messages": Q})
    assert seen[-1]["reasoning_budget_tokens"] == expected < gw.THINK_BUDGET, (seen[-1], expected)
    assert gw.state["done"] == 1, gw.state
    gw.state["suite"] = None


def check_streamed_vote_and_review_merge(port: int) -> None:
    """A streamed qwen38-vote request gets the vote result as one SSE chunk; a non-streamed agent turn gets the
    review answer appended to its first answer."""
    set_answers("Answer: 5", "Answer: 5", "Answer: 6")
    out = call(port, {"model": "qwen38-vote", "messages": Q, "stream": True})
    first = json.loads(out.split("\n\n")[0][len("data: "):])
    assert out.endswith("data: [DONE]\n\n") and first["object"] == "chat.completion.chunk", out
    assert first["choices"][0]["delta"]["content"] == "Answer: 5", first
    set_answers()
    seen.clear()
    tools = [{"type": "function", "function": {"name": "x"}}]
    r = json.loads(call(port, {"model": "qwen38", "messages": [{"role": "user", "content": "fix it"}], "tools": tools}))
    assert len(seen) == 2 and seen[-1]["messages"][-1]["content"] == gw.REVIEW_PROMPT, seen
    assert r["choices"][0]["message"]["content"] == "Answer: 7\n\nAnswer: 7", r


def check_profile_switch_failure(port: int) -> None:
    """A failing profile switch answers 503 with an error body instead of dropping the connection."""
    stub = gw.ensure_profile

    def broken(name: str) -> None:
        raise RuntimeError("llama-server exited with 1")

    gw.ensure_profile = broken
    st, body = request(port, "POST", "/v1/chat/completions", {"model": "qwen38", "messages": Q})
    gw.ensure_profile = stub
    assert st == 503 and json.loads(body)["error"]["type"] == "server_error", (st, body)


def check_helpers() -> None:
    """last_user_text() and parse_stops()."""
    assert gw.last_user_text([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]) == "a"
    assert gw.last_user_text([{"role": "user", "content": [{"type": "text"}]}]) == '[{"type": "text"}]'
    assert gw.last_user_text([]) == ""
    body = {"stop": "x", "a": 1}
    assert gw.parse_stops(body) == ["x"] and body == {"a": 1}
    assert gw.parse_stops({"stop": ("a", "b")}) == ["a", "b"] and gw.parse_stops({}) == []


def main() -> None:
    """Run every scenario in order."""
    port = start()
    check_final_answer_extraction()
    check_request_shaping(port)
    check_vote_majority_and_reconciliation(port)
    check_review_streaming(port)
    check_reconciliation_limits(port)
    check_answer_cap(port)
    check_stop_strings_answer_only(port)
    check_vote_pool_guard(port)
    check_unfinished_attempts(port)
    check_close_thinking(port)
    check_empty_reconciliation(port)
    check_early_stopped_vote(port)
    check_ladder_sampling_profiles(port)
    check_operator_endpoints(port)
    check_streamed_vote_and_review_merge(port)
    check_profile_switch_failure(port)
    check_helpers()
    print("gateway self-check: all passed")


def test_gateway_self_check() -> None:
    """pytest entry point: the same scenarios as `python3 test_gateway.py`."""
    main()


if __name__ == "__main__":
    main()
