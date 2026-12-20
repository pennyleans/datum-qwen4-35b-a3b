"""Compare real HTTP responses with the scalar server, or ask GT1 for a tool call."""
import base64
import http.client
import json
import socket
import subprocess
import sys
import time
from pathlib import Path


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def request(port, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        data = None if body is None else json.dumps(body)
        c.request("GET" if data is None else "POST", path, data, {"Content-Type": "application/json"})
        response = c.getresponse()
        raw = response.read()
        require(response.status == 200, f"{path} returned {response.status}")
        return json.loads(raw)
    finally:
        c.close()


def run(command, vulkan, test):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([str(port) if a is None else a for a in command])
    try:
        for _ in range(600):
            require(proc.poll() is None, "server exited during startup")
            try:
                models = request(port, "/v1/models")
                break
            except OSError:
                time.sleep(0.25)
        else:
            raise RuntimeError("server startup timed out")
        name = models["data"][0]["id"]
        require(request(port, "/api/tags")["models"][0]["name"] == name, "model name mismatch")

        def post(payload, path="/v1/chat/completions"):
            result = request(port, path, payload)
            receipt = result["datum"]
            require(("vk-matrix" in receipt["device"]) == vulkan, "unexpected projection engine")
            require(len(receipt["answer_sha256"]) == 64, "missing answer digest")
            return result

        return test(post, name)
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def cached(answer):
    return answer["usage"]["prompt_tokens_details"]["cached_tokens"]


def tool(description):
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    return {"type": "function", "function": {"name": "get_weather", "description": description,
                                             "parameters": schema}}


def tiny(post, name):
    user = {"role": "user", "content": "Name one prime."}
    a = dict(model=name, messages=[user], temperature=0, max_tokens=8)
    first, repeat = post(a), post(a)
    require(cached(repeat) > 0, "repeat did not reuse a prefix")
    q = dict(a, tools=[tool("Weather for a city")],
             messages=[{"role": "user", "content": "Weather in Paris?"}])
    before = post(q)
    call = {"id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}}
    q["messages"] += [{"role": "assistant", "content": "", "tool_calls": [call]},
                      {"role": "tool", "tool_call_id": "c1", "content": "18 C, clear"}]
    after = post(q)
    require(cached(after) > 0, "tool result did not reuse a prefix")
    branch = post(a)
    text = post(dict(model=name, prompt="The integers are", temperature=0, max_tokens=8),
                "/v1/completions")
    chat = post(dict(a, stream=False, options={"temperature": 0, "num_predict": 8}), "/api/chat")
    require(text["object"] == "text_completion" and chat["done"], "unexpected response")
    replies = [first, repeat, before, after, branch, text, chat]
    hashes = [v["datum"]["answer_sha256"] for v in replies]
    require(hashes[0] == hashes[1] == hashes[4], "repeat answers changed")
    return hashes


def live_tool(post, name):
    content = ("Use get_weather to check the current weather in Paris. "
               "Call it once, then report the result in one sentence.")
    messages = [{"role": "user", "content": content}]
    request_body = dict(model=name, messages=messages, temperature=0, max_tokens=56,
                        tools=[tool("Look up current weather for a city.")], reasoning_effort="none")
    first = post(request_body)
    choice = first["choices"][0]
    assistant = choice["message"]
    calls = assistant.get("tool_calls") or []
    require(choice["finish_reason"] == "tool_calls" and len(calls) == 1, "expected one tool call")
    function = calls[0]["function"]
    require(function["name"] == "get_weather" and json.loads(function["arguments"]) == {"city": "Paris"},
            "unexpected tool arguments")
    messages += [assistant, {"role": "tool", "tool_call_id": calls[0]["id"],
                             "content": "Paris: 18 C and clear."}]
    reply = post(request_body)
    message = reply["choices"][0]["message"]
    answer = (message.get("content") or "").lower()
    require(not message.get("tool_calls") and "18" in answer and "clear" in answer and cached(reply) > 0,
            "unexpected tool follow-up")
    print("PASS generated tool call and simulated result,", cached(reply), "tokens reused")


def live_image(post, name):
    image = Path(__file__).resolve().parents[2] / "fixtures" / "vis.png"
    url = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode("ascii")
    content = [{"type": "image_url", "image_url": {"url": url}},
               {"type": "text", "text": "Name the main shape in this picture in one word."}]
    body = dict(model=name, messages=[{"role": "user", "content": content}],
                temperature=0, max_tokens=16, reasoning_effort="none")
    a, b = post(body), post(body)
    text = a["choices"][0]["message"].get("content") or ""
    require("circle" in text.lower(), "unexpected shape: " + text)
    require(cached(b) > 0 and a["datum"]["answer_sha256"] == b["datum"]["answer_sha256"],
            "repeated image did not reproduce the answer")
    print("PASS repeated picture,", cached(b), "tokens reused")


def main():
    reference, probe, shader, model = sys.argv[1:5]
    if len(sys.argv) in (6, 7):
        test = live_tool if len(sys.argv) == 6 else live_image
        run([probe, shader, None, model, *sys.argv[5:]], True, test)
        return
    require(len(sys.argv) == 5, "expected a reference, probe, shader and model")
    expected = run([reference, "serve", "--keep-alive", "0", "--port", None,
                    "--ctx", "4096", "1", model], False, tiny)
    actual = run([probe, shader, None, model], True, tiny)
    require(expected == actual, "CPU and Vulkan answer digests differ")
    print("PASS seven HTTP replies and prefix reuse")


if __name__ == "__main__":
    main()
