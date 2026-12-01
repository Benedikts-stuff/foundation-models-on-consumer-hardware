#!/usr/bin/env python3
"""Layer B gateway (build plan, Section 'Layer B: gateway').

OpenAI-compatible reverse proxy in front of llama-server. Owns the llama-server process
and restarts it in another profile (fidelity / deep / vote / vision) when needed.
Stdlib only, so the bundle needs no pip install.

Rules on /v1/chat/completions:
  1 defaults      reasoning_effort from the ladder when the client omits it
  2 answer budget client max_tokens = answer budget; thinking budget is added on top
  3 think budget  reasoning_budget_tokens per request, set by the ladder / suite size
  4 model names   qwen38 = one attempt; qwen38-vote = 3 batched attempts (n_cmpl) + vote
  5 review        agent turn ending without tool calls gets one review pass (once per user turn)
  6 profile       deep above ~85K prompt tokens, vision when a message carries an image
  7 ladder        level 1-4 from the session clock or POST /gateway/level
Operator endpoints: GET /gateway/status, POST /gateway/level {"level":n|null},
POST /gateway/suite {"questions":N, "share_min":M}.
"""
import hashlib, http.client, json, os, re, signal, subprocess, sys, threading, time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.environ.get("GW_PROFILES") or os.path.join(HERE, "profiles.json")))  # another model: own file
UP_PORT = CFG["port"]
ENV = os.environ.get

SESSION_MIN = float(ENV("GW_SESSION_MIN", "240"))
# shortcut: placeholder thresholds (minutes since gateway start); set them from rehearsal gate G5.
LADDER_AT = [float(x) for x in ENV("GW_LADDER_AT", "150,195,220").split(",")]
# level-1 thinking tokens per request. 30,720 + ANSWER_CAP 8,192 = 38,912, the max output length the Qwen3 model
# card recommends for math/programming competitions; three such attempts still fit the 120K -kvu vote pool.
THINK_BUDGET = int(ENV("GW_THINK_BUDGET", "30720"))
EFFORT = ENV("GW_EFFORT", "xhigh")  # the template default of Qwen3.8; other models have other levels
REVIEW = ENV("GW_REVIEW", "1") == "1"                    # set 0 when OpenCode's reviewer role is used
# Model-card sampling for thinking mode (temp 1.0, top-p 0.95, top-k 20, set as llama-server defaults): harnesses
# often send temperature 0, which the Qwen card advises against for thinking and which makes vote attempts identical.
FORCE_SAMPLING = ENV("GW_FORCE_SAMPLING", "1") == "1"
VOTE_LOG = ENV("GW_VOTE_LOG", os.path.join(HERE, "logs", "vote.jsonl"))  # per-attempt answers, for pass@1 vs maj@3
SINGLE_LOG = ENV("GW_SINGLE_LOG", os.path.join(HERE, "logs", "single.jsonl"))  # one line per non-streamed single answer
CLOSE_THINKING = ENV("GW_CLOSE_THINKING", "1") == "1"  # see close_thinking()
EMPTY_LOG = ENV("GW_EMPTY_LOG", os.path.join(HERE, "logs", "empty.jsonl"))
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "do_sample")
DEEP_AT, FIDELITY_BELOW = int(ENV("GW_DEEP_AT", "85000")), int(ENV("GW_FIDELITY_BELOW", "40000"))
START = time.time()
REVIEW_PROMPT = ("Before you finish: review the changes you made in this task for correctness and "
                 "clean code. If you find a problem, fix it now with the tools. If everything is "
                 "correct, reply with a short final summary.")
ANSWER_CAP = int(ENV("GW_ANSWER_CAP", "8192"))  # answer tokens after thinking, for requests without tools
ESC = ENV("GW_ESC", "1") == "1"  # stop a vote once two finished attempts agree (see attempts())
BUDGET_MESSAGE = ENV("GW_BUDGET_MESSAGE", "\n\nThe thinking budget is used up. Stop here and state the final answer now.\n")
# E12 test only (NoWait, arXiv 2506.08343): JSON file of [token_id, bias] pairs added to every request; unset = off
LOGIT_BIAS = json.load(open(ENV("GW_LOGIT_BIAS"))) if ENV("GW_LOGIT_BIAS") else None
_va = CFG["profiles"]["vote"]["args"]
VOTE_CTX = int(_va[_va.index("-c") + 1])  # one KV pool (-kvu) shared by the 3 vote attempts
RECONCILE_TAIL = 2000  # characters of each attempt shown to the reconciliation request
RECONCILE_PROMPT = ("Three independent attempts at the question above gave different final answers:\n\n{c}\n\n"
                    "Work out which one is correct (or give the correct one if none is), then give your "
                    "final answer in exactly the format the question asks for.")

state = {"level_forced": None, "suite": None, "done": 0, "secs": 0.0, "tok_s": 40.0,
         "profile": None, "reviewed": set(), "last_prompt_tokens": 0}
lock = threading.Lock()   # one slot, sequential questions (plan: no concurrency)
proc = None


# ---------- ladder ----------
def level():
    if state["level_forced"]:
        return state["level_forced"]
    mins = (time.time() - START) / 60
    return 1 + sum(mins >= t for t in LADDER_AT)


def think_budget(lvl):
    b = THINK_BUDGET if lvl == 1 else THINK_BUDGET // 2
    s = state["suite"]
    if s:  # fit the remaining questions into the remaining share of the session
        left_q = max(1, s["questions"] - state["done"])
        left_s = max(60.0, s["share_min"] * 60 - state["secs"])
        b = min(b, int(left_s / left_q * state["tok_s"] * 0.85))  # 15% left for prefill + answer
    return max(1024, b)


# ---------- server process ----------
def wait_health(timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}")
        try:
            c = http.client.HTTPConnection("127.0.0.1", UP_PORT, timeout=5)
            c.request("GET", "/health")
            if c.getresponse().status == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("llama-server did not become healthy")


def server_cmd(name, port=UP_PORT):
    p = CFG["profiles"][name]
    model = p["model"]
    if model == "models/main.gguf" and ENV("GW_MAIN"):  # start.sh picks the file that fits the free VRAM
        model = ENV("GW_MAIN")
    extra = ["-c", ENV("GW_FIDELITY_CTX")] if name == "fidelity" and ENV("GW_FIDELITY_CTX") else []  # last -c wins
    return [os.path.join(HERE, CFG["binary"]), "-m", os.path.join(HERE, model),
            *CFG["common"], "--port", str(port),
            *[os.path.join(HERE, a) if a.startswith("models/") else a for a in p["args"]], *extra]


def ensure_profile(name):
    global proc
    if state["profile"] == name and proc and proc.poll() is None:
        return
    if proc and proc.poll() is None:
        proc.terminate()
        proc.wait(60)
    cmd = server_cmd(name)
    log = open(os.path.join(HERE, "logs", f"server-{name}.log"), "a")
    print(f"[gateway] starting profile {name}", file=sys.stderr, flush=True)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    state["profile"] = name
    wait_health()


def has_image(msgs):
    return any(isinstance(m.get("content"), list) and
               any(isinstance(p, dict) and p.get("type") in ("image_url", "image") for p in m["content"])
               for m in msgs)


def pick_profile(body, vote):
    if has_image(body.get("messages", [])):
        return "vision"
    if vote:
        return "vote"
    if not os.path.exists(os.path.join(HERE, CFG["profiles"]["deep"]["model"])):
        return "fidelity"  # no Deep weights yet: Fidelity holds up to 131K tokens
    # shortcut: chars/3 overestimates OpenCode JSON (79K real vs >85K est. seen); use /tokenize before relying on Deep.
    est = max(len(json.dumps(body.get("messages", []))) // 3, state["last_prompt_tokens"])
    if est > DEEP_AT or (state["profile"] == "deep" and est > FIDELITY_BELOW):
        return "deep"
    return "fidelity"


def upstream(method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", UP_PORT, timeout=None)
    c.request(method, path, body=body, headers=headers or {})
    return c.getresponse()


def post_json(body):
    r = upstream("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    data = json.loads(r.read() or b"{}")
    if r.status != 200:
        raise UpstreamError(r.status, data)
    return data


class UpstreamError(Exception):
    def __init__(self, status, data):
        super().__init__(status)
        self.status, self.data = status, data


# ---------- request shaping (rules 1-3) ----------
def shape(body):
    lvl = level()
    msgs = body.get("messages", [])
    if "reasoning_effort" not in body:
        tool_step = bool(msgs) and msgs[-1].get("role") == "tool"
        first_turn = sum(m.get("role") == "user" for m in msgs) <= 1
        # Level 4: tool-loop steps at medium. Note: the effort line opens the system prompt,
        # so every xhigh<->medium flip re-reads the whole prompt (see IMPLEMENTATION_LOG).
        body["reasoning_effort"] = "medium" if (lvl >= 4 and tool_step and not first_turn) else EFFORT
    tb = think_budget(lvl)
    body.setdefault("reasoning_budget_tokens", tb)
    # budget forcing (s1, Muennighoff et al. 2025): at the cap, hand over to the answer instead of cutting mid-thought;
    # without it the model kept deriving after </think> until the slot context ran out (E4c server log)
    body.setdefault("reasoning_budget_message", BUDGET_MESSAGE)
    answer = body.pop("max_completion_tokens", None) or body.get("max_tokens")
    if answer:
        answer = int(answer)
        if not body.get("tools"):  # after the thinking cap, cap the answer too (lm-eval sends 32768); agent turns keep theirs
            answer = min(answer, ANSWER_CAP)
        body["max_tokens"] = answer + int(body["reasoning_budget_tokens"])
    body["model"] = "qwen38"
    if LOGIT_BIAS:
        body.setdefault("logit_bias", LOGIT_BIAS)
    if FORCE_SAMPLING:
        for k in SAMPLING_KEYS:
            body.pop(k, None)
    return lvl


def first_stop(text, stops):
    """Position of the first client stop string in text, -1 if none."""
    hits = [i for i in ((text or "").find(x) for x in stops) if i >= 0]
    return min(hits) if hits else -1


def apply_stops(choice, stops):
    """Client stop strings act on the answer only (see chat()). Cuts the content at the first one, as the server would,
    and returns where the first one sits in the reasoning (-1 if nowhere): without this rule the attempt would have
    ended there, inside the thinking block, so the no-fix outcome stays computable."""
    m = choice.get("message") or {}
    i = first_stop(m.get("content"), stops)
    if i >= 0:
        m["content"] = m["content"][:i]
    return first_stop(m.get("reasoning_content"), stops)


def close_thinking(body, choice, mode):
    """Fix for attempts that end their turn inside the thinking block: the template opens <think> in the generation
    prompt, so such an attempt has reasoning but no answer text (E4d: 20 of 33 attempts of the unstopped votes).
    Close the block and let the model write the answer from its own reasoning, as s1 budget forcing does
    (Muennighoff et al. 2025: append the end-of-thinking delimiter). The server's own template builds the prefix, so the
    continuation sees exactly the original context. Every case is logged in full (EMPTY_LOG), so the effect of the fix
    can be scored on the very same attempts. Returns True when the attempt now has answer text."""
    # "length": a model that opens a new thinking block after the forced end re-arms the server's budget and runs out of
    # max_tokens with no answer (possible with Inkling's block format); the answer budget is the client's, so give it back
    m = choice.get("message") or {}
    if choice.get("finish_reason") not in ("stop", "length") or (m.get("content") or "").strip() or m.get("tool_calls") \
            or not m.get("reasoning_content"):
        return False
    q = next((x.get("content") for x in reversed(body.get("messages", [])) if x.get("role") == "user"), "")
    rec = {"t": round(time.time()), "mode": mode, "question": q if isinstance(q, str) else json.dumps(q),
           "reasoning_content": m["reasoning_content"]}
    ct = {"Content-Type": "application/json"}
    try:
        sub = {k: body[k] for k in ("messages", "reasoning_effort", "tools", "chat_template_kwargs") if k in body}
        prompt = json.loads(upstream("POST", "/apply-template", json.dumps(sub), ct).read())["prompt"]
        if prompt.endswith("<think>\n"):  # Qwen3.8: the generation prompt opens <think> (as in E4d)
            prompt += m["reasoning_content"].rstrip() + "\n</think>\n\n"
        else:  # other formats (Inkling: separate thinking and text blocks): the server renders the continuation itself
            sub["messages"] = sub["messages"] + [{"role": "assistant", "reasoning_content": m["reasoning_content"], "content": ""}]
            prompt = json.loads(upstream("POST", "/apply-template", json.dumps(
                dict(sub, continue_final_message="content", add_generation_prompt=False)), ct).read())["prompt"]
        r = upstream("POST", "/completion", json.dumps({"prompt": prompt, "n_predict": ANSWER_CAP, "cache_prompt": True}), ct)
        d = json.loads(r.read() or b"{}")
        if r.status == 200:
            m["content"] = (d.get("content") or "").strip()
            rec.update(fixed_content=m["content"], stop_type=d.get("stop_type"), tokens=d.get("tokens_predicted"))
        else:
            rec["fix_error"] = f"HTTP {r.status}: {d}"
    except (OSError, ValueError, KeyError) as e:  # the attempt stays empty, as without the fix
        rec["fix_error"] = repr(e)
    with open(EMPTY_LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return bool(m.get("content"))


# ---------- vote (rule 4) ----------
def extract(text):
    """(answer, explicit). explicit = taken from \\boxed{} or an 'Answer:' line; otherwise the last line is a weak guess."""
    text = (text or "").strip()
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    lines = re.findall(r"(?im)^\s*\**(?:final\s+)?answer\**\s*[:：]\s*(.+)$", text)
    if boxed:
        a, explicit = boxed[-1], True
    elif lines:
        a, explicit = lines[-1], True
    else:
        a, explicit = (text.splitlines() or [""])[-1], False
    a = re.sub(r"[\s*`$.]+", "", a).lower()
    return (str(int(a)) if a.isdigit() else a), explicit  # "070" == "70"


def final_answer(text):
    return extract(text)[0]


def attempts(body, k=3):
    """k batched attempts (n_cmpl, one shared prefill). With ESC on they are streamed and the request is closed as soon
    as two finished attempts give the same explicit answer: with k=3 the majority is then fixed, so stopping changes no
    outcome, only time (ESC, Li et al. ICLR 2024; short-m@k, Hassid et al. 2025). Closing the connection makes
    llama-server cancel the remaining attempt."""
    if not ESC:
        return post_json(dict(body, n_cmpl=k, stream=False))
    c = http.client.HTTPConnection("127.0.0.1", UP_PORT, timeout=None)
    try:
        c.request("POST", "/v1/chat/completions",
                  json.dumps(dict(body, n_cmpl=k, stream=True, stream_options={"include_usage": True})),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise UpstreamError(r.status, json.loads(r.read() or b"{}"))
        msg = [{"role": "assistant", "content": "", "reasoning_content": ""} for _ in range(k)]
        fin, usage, stopped, chunks = [None] * k, {}, False, 0
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            try:
                ev = json.loads(line[6:])
            except ValueError:
                continue
            usage = ev.get("usage") or usage
            for ch in ev.get("choices") or []:
                i = ch.get("index", 0)
                if not 0 <= i < k:
                    continue
                d = ch.get("delta") or {}
                chunks += bool(d.get("content") or d.get("reasoning_content"))
                msg[i]["content"] += d.get("content") or ""
                msg[i]["reasoning_content"] += d.get("reasoning_content") or ""
                if ch.get("finish_reason") and not fin[i]:
                    fin[i] = ch["finish_reason"]
                    done = [a for a, e in (extract(msg[j]["content"]) for j in range(k) if fin[j]) if a and e]
                    stopped = any(done.count(a) >= 2 for a in done)
            if stopped:
                break
    finally:
        c.close()
    return {"choices": [{"index": i, "message": msg[i], "finish_reason": fin[i]} for i in range(k)],
            "usage": dict(usage) or {"completion_tokens": chunks},  # early stop closes before the usage chunk: ~1 token per delta
            "gateway_esc_stopped": stopped}


def vote(body, stops=()):
    """Self-consistency over 3 batched attempts (Wang et al. 2023). Only explicit answers vote: unfinished attempts
    (thinking cap, context end) must not outvote a finished one. Fixes found in E4: 4/4 vote losses had the right
    answer in a finished attempt (EXPERIMENTS.md E4d)."""
    body = dict(body, stream=False)
    # -kvu: a full pool makes llama-server fail every running attempt ("Context size has been exceeded",
    # server-context.cpp), so the 3 attempts together must fit it. chars/3 overestimates the prompt (safe side).
    fit = VOTE_CTX // 3 - len(json.dumps(body.get("messages", []))) // 3 - 256
    if fit < 1024:
        raise UpstreamError(400, {"error": {"message": "gateway: prompt too long for qwen38-vote, use qwen38",
                                            "type": "invalid_request_error"}})
    body["max_tokens"] = min(int(body.get("max_tokens") or fit), fit)
    t0 = time.time()
    data = attempts(body)
    choices = data["choices"]
    raw = [extract(c["message"].get("content")) for c in choices]  # before the fix: the no-fix vote is recomputable
    fixed = [i for i, c in enumerate(choices) if CLOSE_THINKING and close_thinking(body, c, "vote")]
    stop_in_reasoning = [apply_stops(c, stops) for c in choices]
    ext = [extract(c["message"].get("content")) for c in choices]
    answers = [a for a, _ in ext]
    valid = [i for i, (a, e) in enumerate(ext) if a and e]
    think = [len(c["message"].get("reasoning_content") or "") for c in choices]
    best, n = Counter(answers[i] for i in valid).most_common(1)[0] if valid else ("", 0)
    win, rule = None, None
    if n >= 2:
        win, rule = choices[next(i for i in valid if answers[i] == best)], "majority"
    elif len(valid) == 1:
        win, rule = choices[valid[0]], "single_valid"
    else:
        # only the end of each attempt (result + justification): full texts after a capped think can exceed the
        # per-slot context (seen in E4: 33,677 tokens -> HTTP 400, lm-eval retried the vote)
        pool = valid or list(range(len(choices)))
        cands = "\n\n".join(f"Attempt {k+1}: ...{(choices[i]['message'].get('content') or '').strip()[-RECONCILE_TAIL:]}"
                             for k, i in enumerate(pool))
        rec = dict(body, n_cmpl=1, stream=False, messages=body["messages"] + [
            {"role": "user", "content": RECONCILE_PROMPT.format(c=cands)}])
        try:
            rd = post_json(rec)
            ra, rexp = extract(rd["choices"][0]["message"].get("content"))
            for k in ("completion_tokens", "prompt_tokens"):
                data["usage"][k] = data["usage"].get(k, 0) + rd.get("usage", {}).get(k, 0)
            if ra and rexp:  # an empty or unmarked reconciliation must never overwrite a finished answer
                win, rule = rd["choices"][0], "reconciled"
        except UpstreamError:
            pass
        if win is None:  # shortest finished chain (Hassid et al. 2025: shorter chains are more often right)
            i = min(valid, key=lambda j: think[j]) if valid else 0
            win, rule = choices[i], ("shortest_valid" if valid else "no_valid")
    win["index"] = 0
    data["choices"] = [win]
    data["gateway_vote"] = {"answers": answers, "agreed": n, "rule": rule}
    q = next((m.get("content") for m in reversed(body["messages"]) if m.get("role") == "user"), "")
    with open(VOTE_LOG, "a") as f:
        f.write(json.dumps({"t": round(t0), "question": q if isinstance(q, str) else json.dumps(q), "answers": answers,
                            "explicit": [e for _, e in ext], "answers_raw": [a for a, _ in raw],
                            "explicit_raw": [e for _, e in raw], "fixed": fixed, "stop_in_reasoning": stop_in_reasoning, "think_chars": think, "agreed": n, "rule": rule,
                            "reconciled": rule in ("reconciled", "shortest_valid", "no_valid") and len(valid) != 1,
                            "final": final_answer(win["message"].get("content")),
                            "completion_tokens": data.get("usage", {}).get("completion_tokens"),
                            "esc_stopped": data.get("gateway_esc_stopped", False),
                            "seconds": round(time.time() - t0, 1)}) + "\n")
    return data


# ---------- review (rule 5) ----------
def review_key(msgs):
    last_user = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
    return hashlib.sha256(json.dumps(msgs[:last_user + 1], sort_keys=True).encode()).hexdigest()


def wants_review(body, lvl):
    if not (REVIEW and lvl < 3 and body.get("tools")):
        return None
    k = review_key(body["messages"])
    return None if k in state["reviewed"] else k


def review_request(body, content, reasoning):
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    return dict(body, messages=body["messages"] + [msg, {"role": "user", "content": REVIEW_PROMPT}])


def merge_review(first, second):
    m1, m2 = first["choices"][0]["message"], second["choices"][0]["message"]
    m2["content"] = ((m1.get("content") or "") + "\n\n" + (m2.get("content") or "")).strip()
    return second


# ---------- HTTP ----------
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        sys.stderr.write("[gateway] " + (fmt % a) + "\n")

    def send_json(self, obj, status=200):
        b = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def do_GET(self):
        if self.path == "/gateway/status":
            return self.send_json({k: v for k, v in state.items() if k != "reviewed"} |
                                  {"level": level(), "think_budget": think_budget(level()),
                                   "minutes": round((time.time() - START) / 60, 1)})
        if self.path in ("/v1/models", "/models"):
            return self.send_json({"object": "list", "data": [
                {"id": "qwen38", "object": "model", "owned_by": "local"},
                {"id": "qwen38-vote", "object": "model", "owned_by": "local"}]})
        self.passthrough("GET", b"")

    def do_POST(self):
        raw = self.body()
        if self.path == "/gateway/level":
            state["level_forced"] = json.loads(raw).get("level")
            return self.send_json({"level": level()})
        if self.path == "/gateway/suite":
            d = json.loads(raw)
            state["suite"] = {"questions": int(d["questions"]),
                              "share_min": float(d.get("share_min", SESSION_MIN - (time.time() - START) / 60))}
            state["done"], state["secs"] = 0, 0.0
            return self.send_json(state["suite"])
        if self.path.rstrip("/") in ("/v1/chat/completions", "/chat/completions"):
            return self.chat(json.loads(raw))
        with lock:
            ensure_profile(state["profile"] or "fidelity")
            self.passthrough("POST", raw)

    def passthrough(self, method, raw):
        if not state["profile"]:
            with lock:
                ensure_profile("fidelity")
        hdr = {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "authorization", "accept")}
        r = upstream(method, self.path, raw or None, hdr)
        self.relay(r)

    def relay(self, r, chunk_filter=None):
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("transfer-encoding", "content-length", "connection"):
                self.send_header(k, v)
        stream = "text/event-stream" in (r.getheader("Content-Type") or "")
        if not stream:
            b = r.read()
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return None
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        return self.pump(r, chunk_filter)

    def pump(self, r, chunk_filter=None):
        """Copy SSE lines; chunk_filter may swallow lines (returns False). Returns collected info."""
        info = {"content": "", "reasoning": "", "tool_calls": False, "usage": None, "finish": None}
        for line in r:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                try:
                    ev = json.loads(line[6:])
                    ch = (ev.get("choices") or [{}])[0]
                    d = ch.get("delta") or {}
                    info["finish"] = ch.get("finish_reason") or info["finish"]
                    info["content"] += d.get("content") or ""
                    info["reasoning"] += d.get("reasoning_content") or ""
                    info["tool_calls"] |= bool(d.get("tool_calls"))
                    if ev.get("usage") or ev.get("timings"):
                        info["usage"] = ev
                except ValueError:
                    pass
            if chunk_filter is None or chunk_filter(line):
                self.wfile.write(line)
                self.wfile.flush()
        return info

    def chat(self, body):
        vote_req = body.get("model") == "qwen38-vote"
        t0 = time.time()
        # Client stop strings act on the answer only. llama-server matches them in the reasoning too, and lm-eval's AIME
        # task sends "Question:", which the model writes when it re-reads the prompt: E4d attempts ended there, inside
        # <think>, with no answer text (EXPERIMENTS.md E9). shortcut: streamed answers are not cut at a stop string.
        stops = body.pop("stop", None) or []
        stops = [stops] if isinstance(stops, str) else list(stops)
        with lock:
            lvl = shape(body)
            vote_on = vote_req and lvl == 1
            try:
                ensure_profile(pick_profile(body, vote_on))
                if vote_on:
                    data = vote(body, stops)
                    self.reply(data, body.get("stream"), t0)
                    return
                rk = wants_review(body, lvl)
                if body.get("stream"):
                    self.chat_stream(body, rk, t0)
                else:
                    data = post_json(body)
                    ch = data["choices"][0]
                    # shortcut: streamed requests are not fixed; add it if a streaming client hits it
                    fixed = CLOSE_THINKING and close_thinking(body, ch, "single")
                    sr = apply_stops(ch, stops)
                    msg = ch["message"]
                    q = next((x.get("content") for x in reversed(body.get("messages", [])) if x.get("role") == "user"), "")
                    with open(SINGLE_LOG, "a") as f:
                        f.write(json.dumps({"t": round(t0), "question": q if isinstance(q, str) else json.dumps(q),
                                            "finish_reason": ch.get("finish_reason"), "fixed": bool(fixed),
                                            "stop_in_reasoning": sr, "think_chars": len(msg.get("reasoning_content") or ""),
                                            "final": final_answer(msg.get("content")),
                                            "completion_tokens": data.get("usage", {}).get("completion_tokens"),
                                            "seconds": round(time.time() - t0, 1)}) + "\n")
                    if rk and data["choices"][0].get("finish_reason") == "stop" and not msg.get("tool_calls"):
                        state["reviewed"].add(rk)
                        data = merge_review(data, post_json(review_request(
                            body, msg.get("content"), msg.get("reasoning_content"))))
                    self.reply(data, False, t0)
            except UpstreamError as e:
                self.send_json(e.data, e.status)
            except RuntimeError as e:  # profile switch failed: answer cleanly instead of dropping the connection
                self.send_json({"error": {"message": f"gateway: {e}", "type": "server_error"}}, 503)

    def chat_stream(self, body, rk, t0):
        body.setdefault("stream_options", {"include_usage": True})
        r = upstream("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        if r.status != 200:
            raise UpstreamError(r.status, json.loads(r.read() or b"{}"))
        held = []

        def hold_tail(line):  # with a review pending, keep finish/[DONE] back until we know
            s = line.strip()
            if rk and (s == b"data: [DONE]" or b'"finish_reason":"stop"' in line.replace(b" ", b"")):
                held.append(line)
                return False
            return True

        info = self.relay(r, hold_tail)
        if rk and info["finish"] == "stop" and not info["tool_calls"]:
            state["reviewed"].add(rk)
            self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"content":"\\n\\n"}}]}\n\n')
            r2 = upstream("POST", "/v1/chat/completions",
                          json.dumps(review_request(body, info["content"], info["reasoning"])),
                          {"Content-Type": "application/json"})
            info = self.pump(r2)
        else:
            for line in held:
                self.wfile.write(line)
        self.wfile.flush()
        self.account(info.get("usage"), t0)

    def reply(self, data, stream, t0):
        self.account(data.get("usage") and data, t0)
        if not stream:
            return self.send_json(data)
        m = data["choices"][0]["message"]
        chunk = {"id": data.get("id"), "object": "chat.completion.chunk", "model": data.get("model"),
                 "choices": [{"index": 0, "delta": {k: m[k] for k in ("role", "content", "reasoning_content", "tool_calls") if m.get(k)},
                              "finish_reason": data["choices"][0].get("finish_reason")}],
                 "usage": data.get("usage")}
        b = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def account(self, ev, t0):
        state["done"] += 1
        state["secs"] += time.time() - t0
        if not ev:
            return
        u, t = ev.get("usage") or {}, ev.get("timings") or {}
        state["last_prompt_tokens"] = u.get("prompt_tokens", state["last_prompt_tokens"])
        if t.get("predicted_per_second"):
            state["tok_s"] = 0.8 * state["tok_s"] + 0.2 * t["predicted_per_second"]


def main():
    if sys.argv[1:2] == ["--server-cmd"]:  # used by start.sh --server-only
        print("\0".join(server_cmd(sys.argv[2], int(sys.argv[3]))), end="")
        return
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    for sig in (signal.SIGINT, signal.SIGTERM):  # also when started with SIGINT ignored (background job)
        signal.signal(sig, lambda *_: sys.exit(0))  # run the finally below, so llama-server stops too
    host, port = ENV("GW_HOST", "127.0.0.1"), int(ENV("GW_PORT", "8080"))
    srv = ThreadingHTTPServer((host, port), H)  # bind first: a busy port must not leave a server behind
    try:
        ensure_profile(ENV("GW_PROFILE", "fidelity"))
        print(f"[gateway] ready on http://{host}:{port}/v1  models: qwen38, qwen38-vote", file=sys.stderr, flush=True)
        srv.serve_forever()
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            proc.wait(60)


if __name__ == "__main__":
    main()
