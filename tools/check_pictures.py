#!/usr/bin/env python3
"""Asks a running datum serve (started with --mmproj) about pictures, as an OpenAI or Ollama client would.
usage: check_pictures.py PORT
Pictures: assets/datum.png (text: DATUM, Qwen4-35B-A3B, INFERENCE YOU CAN VERIFY.) and fixtures/vis.png (a color
gradient with a pale blue circle). Prints each answer with its timing and reuse; PASS or FAIL per check:
the text in the banner is read, the same request twice gives the same bytes at temperature 0, a follow-up turn
with the same picture reuses the picture's cells, and Ollama's images field gives the OpenAI part's answer."""
import base64, http.client, json, os, sys, time

port = int(sys.argv[1])
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def b64(p): return base64.b64encode(open(os.path.join(here, p), "rb").read()).decode()
banner, grad = b64("assets/datum.png"), b64("fixtures/vis.png")
fails = 0

def note(ok, what):
    global fails
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    fails += not ok

def call(path, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    t = time.time()
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); d = r.read(); c.close()
    return r.status, json.loads(d), time.time() - t

def chat(msgs, label):
    st, j, dt = call("/v1/chat/completions", {"model": "gt1", "messages": msgs, "temperature": 0, "max_tokens": 400, "reasoning_effort": "none"})
    if st != 200: print(f"{label}: HTTP {st} {j}"); return None, None
    m = j["choices"][0]["message"]; u = j["usage"]
    print(f"--- {label}: {dt:.1f} s, prompt {u['prompt_tokens']} ids ({u['prompt_tokens_details']['cached_tokens']} reused), answer {u['completion_tokens']}")
    print(m.get("content", ""))
    return m.get("content", ""), u

q1 = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + banner}},
                                    {"type": "text", "text": "Read every piece of text in this image, exactly as written."}]}]
a1, u1 = chat(q1, "banner, read the text")
up = (a1 or "").upper()
note(a1 is not None and "DATUM" in up and "VERIFY" in up and "QWEN4" in up.replace(" ", ""), "the banner's text is read (DATUM, Qwen4-35B-A3B, VERIFY)")
a1b, _ = chat(q1, "banner again")
note(a1 is not None and a1 == a1b, "the same picture request twice: the same answer bytes")
q2 = q1 + [{"role": "assistant", "content": a1 or ""}, {"role": "user", "content": "What colors is the banner made of?"}]
a2, u2 = chat(q2, "banner, follow-up turn")
note(u2 is not None and u2["prompt_tokens_details"]["cached_tokens"] >= u1["prompt_tokens"] - 8, "a follow-up turn reuses the picture's cells")
q3 = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + grad}},
                                    {"type": "text", "text": "Describe this picture: its colors and any shapes."}]}]
a3, _ = chat(q3, "gradient, describe")
note(a3 is not None and "circle" in (a3 or "").lower(), "the gradient picture: a circle is named")
st, j, dt = call("/api/chat", {"model": "gt1", "stream": False, "options": {"temperature": 0, "num_predict": 400}, "think": False,
                               "messages": [{"role": "user", "content": "Describe this picture: its colors and any shapes.", "images": [grad]}]})
c4 = j.get("message", {}).get("content", "") if st == 200 else None
print(f"--- Ollama images: HTTP {st}, {dt:.1f} s\n{c4}")
note(st == 200 and c4 is not None and len(c4) > 0, "Ollama's images field is answered")
print("check_pictures: " + ("all PASS" if not fails else f"{fails} FAIL"))
sys.exit(1 if fails else 0)
