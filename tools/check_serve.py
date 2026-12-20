#!/usr/bin/env python3
"""Checks datum serve over HTTP, as editors, Open WebUI and the OpenAI and Ollama clients call it.
usage: check_serve.py DATUM TARGET MODEL... [--port P] [--max N] [--ctx N]
Starts the server, runs the checks, stops it. Prints PASS or FAIL per check; exit 0 only when all pass.
Any model works: the checks compare answers with each other (temperature 0 and seeded answers repeat
byte for byte, whatever was asked before, streamed or not), and JSON answers must parse and follow the
schema, so a random synthetic model is enough."""
import tempfile
import http.client, json, os, socket, subprocess, sys, threading, time

args = [a for a in sys.argv[1:]]
port, mx = 18000 + os.getpid() % 1000, 24
if "--port" in args: i = args.index("--port"); port = int(args[i + 1]); del args[i:i + 2]
if "--max" in args: i = args.index("--max"); mx = int(args[i + 1]); del args[i:i + 2]
ctx = 4096
if "--ctx" in args: i = args.index("--ctx"); ctx = int(args[i + 1]); del args[i:i + 2]
datum, target, models = args[0], args[1], args[2:]
fails = 0

def note(ok, what):
    global fails
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    fails += not ok

def call(method, path, body=None, stream=False, timeout=600):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
    r = c.getresponse()
    if stream: return r, c
    d = r.read()
    c.close()
    try: return r.status, json.loads(d)
    except ValueError: return r.status, d

def sse(path, body):
    r, c = call("POST", path, body, stream=True)
    events = []
    for line in r:
        line = line.decode().rstrip("\n")
        if path.startswith("/v1"):
            if line.startswith("data: "):
                if line == "data: [DONE]": events.append("[DONE]"); break
                events.append(json.loads(line[6:]))
        elif line: events.append(json.loads(line))
    c.close()
    return r.status, r.getheader("Content-Type"), events

# A small undrained stderr pipe can stall the server on Windows.
server_log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
proc = subprocess.Popen([datum, "serve", "--port", str(port), "--ctx", str(ctx), target] + models, stderr=server_log, text=True)
for _ in range(600):
    try: socket.create_connection(("127.0.0.1", port), 0.2).close(); break
    except OSError:
        if proc.poll() is not None:
            server_log.seek(0)
            print("FAIL the server did not start:", server_log.read())
            sys.exit(1)
        time.sleep(0.5)

try:
    st, m = call("GET", "/v1/models")
    name = m["data"][0]["id"] if st == 200 else None
    st2, tags = call("GET", "/api/tags")
    st3, ver = call("GET", "/api/version")
    st4, _ = call("GET", "/health")
    note(st == st2 == st3 == st4 == 200 and tags["models"][0]["name"] == name and "version" in ver, f"models, tags, version, health (model {name})")

    msgs = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Name three primes and say why 9 is not one."}]
    A = {"model": name, "messages": msgs, "max_tokens": mx, "temperature": 0}
    B = {"model": name, "messages": [{"role": "user", "content": "Write a haiku about integer arithmetic."}], "max_tokens": mx, "temperature": 0}
    st, a1 = call("POST", "/v1/chat/completions", A)
    st, a2 = call("POST", "/v1/chat/completions", A)
    st, b1 = call("POST", "/v1/chat/completions", B)
    st, a3 = call("POST", "/v1/chat/completions", A)
    sha = lambda r: r["datum"]["answer_sha256"]
    note(a1["datum"].get("think_max") == 3000, f"the reasoning cap defaults to 3000 ids (the receipt says {a1['datum'].get('think_max')})")
    note(st == 200 and sha(a1) == sha(a2) == sha(a3) and a1["choices"][0]["message"] == a3["choices"][0]["message"],
         f"temperature 0: the same request gives the same answer, before and after another ({sha(a1)[:12]})")
    note(a2["usage"]["prompt_tokens_details"]["cached_tokens"] == a2["usage"]["prompt_tokens"] - 1 and a3["usage"]["prompt_tokens_details"]["cached_tokens"] > 0,
         f"prefix reuse: {a2['usage']['prompt_tokens_details']['cached_tokens']} of {a2['usage']['prompt_tokens']} prompt ids reused on a repeat, "
         f"{a3['usage']['prompt_tokens_details']['cached_tokens']} after another conversation")

    u, ct = a1["usage"], a1["usage"]["completion_tokens"]
    rt = u.get("completion_tokens_details", {}).get("reasoning_tokens", -1)
    note(0 < rt <= ct and (not a1["choices"][0]["message"].get("content") or rt < ct),
         f"usage counts the reasoning apart: {rt} of {ct} answer ids")

    # a conversation that grows: the second turn reuses the first
    m2 = msgs + [{"role": "assistant", "content": a1["choices"][0]["message"].get("content") or "ok",
                  "reasoning_content": a1["choices"][0]["message"].get("reasoning_content", "")}, {"role": "user", "content": "And 15?"}]
    st, c2 = call("POST", "/v1/chat/completions", dict(A, messages=m2))
    note(st == 200 and c2["usage"]["prompt_tokens_details"]["cached_tokens"] >= a1["usage"]["prompt_tokens"] - 1,
         f"multi-turn: turn 2 reuses {c2['usage']['prompt_tokens_details']['cached_tokens']} of {c2['usage']['prompt_tokens']} prompt ids")

    # two conversations by turns: each comes back from the stash, its answers unchanged
    words = "integer arithmetic gives the same bytes on every machine so an answer can be checked by anyone who runs it again".split()
    long = lambda seed: " ".join(words[(i * seed + i // 7) % len(words)] for i in range(240))
    LA = dict(A, messages=[{"role": "user", "content": "Summarize: " + long(3)}])
    LB = dict(A, messages=[{"role": "user", "content": "Translate: " + long(5)}])
    st, la1 = call("POST", "/v1/chat/completions", LA)
    st, lb1 = call("POST", "/v1/chat/completions", LB)
    st, la2 = call("POST", "/v1/chat/completions", LA)
    st, lb2 = call("POST", "/v1/chat/completions", LB)
    LA2 = dict(LA, messages=LA["messages"] + [{"role": "assistant", "content": la1["choices"][0]["message"].get("content") or "ok",
               "reasoning_content": la1["choices"][0]["message"].get("reasoning_content", "")}, {"role": "user", "content": "Shorter."}])
    st, la3 = call("POST", "/v1/chat/completions", LA2)
    ca, cb = la2["usage"]["prompt_tokens_details"]["cached_tokens"], lb2["usage"]["prompt_tokens_details"]["cached_tokens"]
    note(sha(la2) == sha(la1) and sha(lb2) == sha(lb1) and ca == la2["usage"]["prompt_tokens"] - 1 and cb == lb2["usage"]["prompt_tokens"] - 1 and
         la3["usage"]["prompt_tokens_details"]["cached_tokens"] >= ca,
         f"two conversations by turns: each comes back from the stash ({ca} of {la2['usage']['prompt_tokens']} and {cb} of {lb2['usage']['prompt_tokens']} "
         f"prompt ids reused), answers unchanged; the next turn reuses {la3['usage']['prompt_tokens_details']['cached_tokens']}")

    # streaming equals the whole answer
    st, ct, ev = sse("/v1/chat/completions", dict(A, stream=True, stream_options={"include_usage": True}))
    text = "".join(e["choices"][0]["delta"].get("content") or "" for e in ev if isinstance(e, dict) and e.get("choices"))
    reas = "".join(e["choices"][0]["delta"].get("reasoning_content") or "" for e in ev if isinstance(e, dict) and e.get("choices"))
    fin = [e["choices"][0]["finish_reason"] for e in ev if isinstance(e, dict) and e.get("choices") and e["choices"][0]["finish_reason"]]
    usage = [e for e in ev if isinstance(e, dict) and e.get("usage") and not e.get("choices")]
    msg = a1["choices"][0]["message"]
    note(st == 200 and ct.startswith("text/event-stream") and ev[-1] == "[DONE]" and ev[0]["choices"][0]["delta"].get("role") == "assistant" and
         text == (msg.get("content") or "") and reas == (msg.get("reasoning_content") or "") and fin == [a1["choices"][0]["finish_reason"]] and len(usage) == 1,
         f"OpenAI streaming: {len(ev)} events give the whole answer's reasoning and text, one finish, usage last")

    # Ollama chat, streamed and not
    O = {"model": name, "messages": msgs, "options": {"temperature": 0, "num_predict": mx}}
    st, o1 = call("POST", "/api/chat", dict(O, stream=False))
    st2, ct, ev = sse("/api/chat", O)
    ot = "".join(e["message"].get("content", "") for e in ev)
    oth = "".join(e["message"].get("thinking", "") for e in ev)
    note(st == st2 == 200 and ct.startswith("application/x-ndjson") and ev[-1]["done"] and o1["done"] and ot == o1["message"]["content"] == (msg.get("content") or "") and
         oth == o1["message"].get("thinking", "") == (msg.get("reasoning_content") or ""),
         "Ollama chat: streamed and whole equal each other and the OpenAI answer")
    st, g1 = call("POST", "/api/generate", {"model": name, "prompt": "Count to five.", "stream": False, "options": {"temperature": 0, "num_predict": mx}})
    st2, ld = call("POST", "/api/generate", {"model": name, "prompt": ""})
    note(st == st2 == 200 and g1["done"] and "response" in g1 and ld.get("done_reason") == "load", "Ollama generate, and the empty prompt that loads a model")

    # seeded sampling repeats; another seed differs (a confident model may need a few)
    S = dict(B, temperature=1.0, top_p=0.95, seed=7)
    st, s1 = call("POST", "/v1/chat/completions", S)
    st, s2 = call("POST", "/v1/chat/completions", A)
    st, s3 = call("POST", "/v1/chat/completions", S)
    for seed in range(8, 16):
        st, s4 = call("POST", "/v1/chat/completions", dict(S, seed=seed))
        if sha(s4) != sha(s1): break
    note(sha(s1) == sha(s3) and s1["datum"]["sampler"]["seed"] == 7 and sha(s4) != sha(s1),
         f"seeded sampling: seed 7 repeats ({sha(s1)[:12]}); " + (f"seed {seed} differs" if sha(s4) != sha(s1) else "seeds 8 to 15 give its ids"))

    # stop strings
    st, nt = call("POST", "/v1/chat/completions", dict(A, reasoning_effort="none"))
    note("think_max" not in nt["datum"], "with reasoning off the receipt names no reasoning cap")
    whole = nt["choices"][0]["message"].get("content") or ""
    # three characters from the middle, none of them U+FFFD: that one stands for bytes that are not UTF-8, and the
    # server matches stop strings against the bytes
    cut = next((whole[i:i + 3] for i in range(len(whole) // 2, len(whole) - 2) if "\ufffd" not in whole[i:i + 3]), None) if len(whole) > 8 else None
    if cut:
        st, sp = call("POST", "/v1/chat/completions", dict(A, reasoning_effort="none", stop=[cut]))
        got = sp["choices"][0]["message"].get("content") or ""
        note(st == 200 and got == whole[:whole.index(cut)].rstrip() and sp["choices"][0]["finish_reason"] == "stop", f"stop string {cut!r} ends the text before it")
    else:
        print("SKIP stop string: the answer has no text at this length")

    # JSON mode and JSON schema
    schema = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 20}, "age": {"type": "integer", "minimum": 0, "maximum": 130},
              "tags": {"type": "array", "items": {"enum": ["a", "b", "c"]}, "maxItems": 3}}, "required": ["name", "age", "tags"]}
    ok, n = 0, 0
    for t, seed in ((0, 0), (0.8, 1), (1.2, 2), (1.2, 3)):
        J = {"model": name, "messages": [{"role": "user", "content": "A person as JSON."}], "max_tokens": 160, "temperature": t, "seed": seed, "reasoning_effort": "none",
             "response_format": {"type": "json_schema", "json_schema": {"name": "person", "strict": True, "schema": schema}}}
        st, j = call("POST", "/v1/chat/completions", J)
        if j["choices"][0]["finish_reason"] != "stop": continue
        n += 1
        try:
            v = json.loads(j["choices"][0]["message"]["content"])
            ok += set(v) == {"name", "age", "tags"} and isinstance(v["age"], int) and 0 <= v["age"] <= 130 and len(v["name"]) <= 20 and set(v["tags"]) <= {"a", "b", "c"}
        except ValueError: pass
    st, jo = call("POST", "/api/chat", {"model": name, "messages": [{"role": "user", "content": "JSON please"}], "format": "json", "stream": False, "think": False,
                                         "options": {"temperature": 0.7, "seed": 3, "num_predict": 160}})
    jo_ok = jo["done_reason"] != "stop"
    try: jo_ok = jo_ok or isinstance(json.loads(jo["message"]["content"]), dict)
    except ValueError: pass
    note(n > 0 and ok == n and jo_ok, f"JSON schema: {ok} of {n} finished answers parse and follow the schema; Ollama format json gives an object")
    st, e = call("POST", "/v1/chat/completions", dict(A, response_format={"type": "json_schema", "json_schema": {"schema": {"type": "string", "pattern": "^a"}}}))
    note(st == 400 and "pattern" in e["error"]["message"], "a schema keyword that is not checked is refused by name")

    # tools render and answer
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    st, t1 = call("POST", "/v1/chat/completions", dict(A, tools=tools, messages=[{"role": "user", "content": "Weather in Paris?"}]))
    st2, t2 = call("POST", "/v1/chat/completions", dict(A, tools=tools, messages=[{"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "18 C, clear"}]))
    note(st == st2 == 200 and t2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, f"tools: a request with tools, and the turn after a tool result ({t1['choices'][0]['finish_reason']})")

    # text completions
    st, tc = call("POST", "/v1/completions", {"model": name, "prompt": "The integers are", "max_tokens": 8, "temperature": 0})
    note(st == 200 and tc["object"] == "text_completion" and "text" in tc["choices"][0], "OpenAI text completions")

    # refusals
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30); c.request("POST", "/v1/chat/completions", "{not json", {"Content-Type": "application/json"}); r1 = c.getresponse().status; c.close()
    r2, _ = call("POST", "/v1/chat/completions", {"model": name})
    r3, _ = call("POST", "/v1/chat/completions", dict(A, n=2))
    r4, e4 = call("POST", "/v1/chat/completions", dict(A, messages=[{"role": "user", "content": "word " * (ctx + 1)}]))
    r5, _ = call("POST", "/v1/chat/completions", dict(A, messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]))
    r6, _ = call("GET", "/v1/nothing")
    codes = (r1, r2, r3, r4, r5, r6)
    note(codes == (400, 400, 400, 400, 400, 404) and e4["error"]["code"] == "context_length_exceeded",
         f"refusals: bad JSON, no messages, n 2, a prompt past the context, an image, an unknown path {codes}")

    # requests at once wait their turn and answer as if alone
    res = {}
    def go(k, body): res[k] = call("POST", "/v1/chat/completions", body)[1]
    th = [threading.Thread(target=go, args=(k, body)) for k, body in (("a", A), ("b", B), ("s", S))]
    for t in th: t.start()
    for t in th: t.join()
    note(sha(res["a"]) == sha(a1) and sha(res["b"]) == sha(b1) and sha(res["s"]) == sha(s1), "three requests at once: each answer equals its answer alone")

    # a client that goes away stops its answer
    body = json.dumps(dict(A, stream=True, max_tokens=100000)).encode()
    sk = socket.create_connection(("127.0.0.1", port), 30)
    sk.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    sk.recv(4096); sk.close()
    t0 = time.time()
    st, a4 = call("POST", "/v1/chat/completions", A)
    note(st == 200 and sha(a4) == sha(a1), f"a client that leaves mid-answer frees the model ({time.time() - t0:.1f} s to the next answer, which is unchanged)")

    # Release the first context before starting the reload test. Both servers
    # otherwise need to fit the full model on the same device at once.
    proc.terminate()
    try: proc.wait(10)
    except subprocess.TimeoutExpired: proc.kill(); proc.wait()

    # --keep-alive: the model leaves memory when idle, and the next request loads it again with the same answer
    if os.name == "nt":
        print("SKIP idle reload (resident Windows server)")
    else:
        import tempfile
        lf = tempfile.TemporaryFile("w+")
        kp = subprocess.Popen([datum, "serve", "--port", str(port + 1), "--ctx", "4096", "--keep-alive", "2", target] + models, stderr=lf, text=True)
        try:
            port0, port = port, port + 1
            for _ in range(600):
                try: socket.create_connection(("127.0.0.1", port), 0.2).close(); break
                except OSError: time.sleep(0.5)
            st, ps0 = call("GET", "/api/ps")
            st, k1 = call("POST", "/v1/chat/completions", A)
            st, ps1 = call("GET", "/api/ps")
            gone_at = None
            for _ in range(40):
                time.sleep(0.5)
                if call("GET", "/api/ps")[1]["models"] == []: gone_at = True; break
            st2, k2 = call("POST", "/v1/chat/completions", A)
            st, ps2 = call("GET", "/api/ps")
            lf.seek(0); log = lf.read()
            note(ps0["models"] == [] and len(ps1["models"]) == 1 and ps1["models"][0]["expires_at"] != "2999-01-01T00:00:00Z" and gone_at and st2 == 200
                 and sha(k1) == sha(k2) == sha(a1) and len(ps2["models"]) == 1 and log.count("left memory") == 1 and log.count("loading the model") == 2,
                 "--keep-alive: nothing in memory before the first request; the worker leaves when idle, /api/ps says so, and the next request loads it again with the same answer")
        finally:
            port = port0
            kp.terminate()
            try: kp.wait(10)
            except subprocess.TimeoutExpired: kp.kill()
finally:
    proc.terminate()
    try: proc.wait(10)
    except subprocess.TimeoutExpired: proc.kill()
    server_log.close()
print("FAIL" if fails else "PASS", f"datum serve: {fails} checks failed" if fails else "datum serve: every check passed")
sys.exit(1 if fails else 0)
