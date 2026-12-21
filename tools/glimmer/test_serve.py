"""Loopback integration tests against a dedicated local instance of serve.py."""
import http.client
import json
from pathlib import Path
import sys
import time

def call(prompt,stream=False,cancel=False,limit=256):
    con=http.client.HTTPConnection("127.0.0.1",11436,timeout=150)
    body=dict(model="glimmer-1.5",stream=stream,messages=[dict(role="user",content=prompt)],
              reasoning_effort="low",max_tokens=limit)
    con.request("POST","/v1/chat/completions",json.dumps(body),{"Content-Type":"application/json"})
    r=con.getresponse()
    assert r.status==200
    if stream:
        text=''
        for line in r:
            if not line.strip():continue
            if line==b"data: [DONE]\n":break
            row=json.loads(line.removeprefix(b"data: "))
            if cancel:
                r.close()
                con.close()
                return
            text+=row["choices"][0]["delta"].get("content","")
        result=text
    else:
        row=json.load(r)
        result=row["choices"][0]["message"]["content"]
    con.close()
    return row["id"],result

if __name__=='__main__':
    prompt=Path('fixtures/bus.txt').read_text().rstrip('\n')
    expected=json.loads(Path('fixtures/bus.json').read_bytes())
    first,plain=call(prompt)
    call("zero one two three "*1024+prompt,True,True)
    time.sleep(.5)
    last,streamed=call(prompt,True)
    assert plain==streamed and 'return' in plain
    time.sleep(.3)
    rows={r['id']:r for r in map(json.loads,Path(sys.argv[1]).read_text().splitlines())}
    assert rows[first]["output_sha"]==rows[last]["output_sha"]==expected["generated_sha256"]
    assert rows[first]["logits_sha"]==rows[last]["logits_sha"]
    assert rows[last]["cached"]==rows[last]["input"]
    assert any(r["finish"]=="cancelled" and r["at"]>=rows[first]["at"] for r in rows.values())
    print("PASS stream and JSON, cancellation and exact pinned replay")
