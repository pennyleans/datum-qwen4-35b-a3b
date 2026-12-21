"""OpenAI text messages to Meta's pinned template, and Glimmer channels back."""
from copy import deepcopy
import html
import json
import re
from tokenizers.decoders import DecodeStream
from chat.chat import (PINS, Generation, ImmutableSandboxedEnvironment, Tokenizer,
                       checked, raise_exception)

class Template:
    def __init__(self, model):
        files = json.loads(PINS.read_bytes())["files"]
        self.tok = Tokenizer.from_buffer(checked(model, "tokenizer.json", files))
        self.bos = json.loads(checked(model, "tokenizer_config.json", files))["bos_token"]
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                    extensions=[Generation, "jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = raise_exception
        self.render = env.from_string(checked(model, "chat_template.jinja", files).decode()).render

    def prompt(self, request, effort):
        messages = deepcopy(request["messages"])
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages required")
        for m in messages:
            if m["role"] not in ("system","developer","user","assistant","tool"):
                raise ValueError("unsupported role")
            content = m.get("content")
            if isinstance(content, list):
                if any(p["type"] not in ("text","input_text","output_text") for p in content):
                    raise ValueError("text only")
            elif content is not None and not isinstance(content, str):
                raise ValueError("expected text")
            if m["role"]=="tool" and m.get("name"):
                m["name"]="functions."+m["name"]
            for call in m.get("tool_calls") or []:
                f = call["function"]
                f["name"]="functions."+f["name"]
                if isinstance(f["arguments"], str):
                    f["arguments"] = json.loads(f["arguments"])
                if not isinstance(f["arguments"], dict):
                    raise ValueError("expected argument object")
        tools = deepcopy(request.get("tools") or [])
        if request.get("tool_choice") == "none":
            tools = []
        elif request.get("tool_choice") not in ("auto",None):
            raise ValueError("only auto or none tool choice supported")
        schemas = {}
        for tool in tools:
            f = tool["function"]
            if not f["name"]:raise ValueError("missing tool name")
            # Give even a flat OpenAI tool list an unambiguous namespace.
            name = f["name"] = "functions."+f["name"]
            if not re.fullmatch(r'[\w.:-]+',name) or name in ("user","self","commentary") or name in schemas:
                raise ValueError("invalid or duplicate tool")
            schemas[name] = f.get("parameters") or {}
        text = self.render(messages=messages,tools=tools,bos_token=self.bos,
                           reasoning_effort=effort,add_generation_prompt=True,current_date=None)
        ids = self.tok.encode(text,add_special_tokens=False).ids
        if not ids or ids[0]!=200000 or any(t in (200091,200092) for t in ids):
            raise ValueError("invalid text input")
        return ids,schemas

INVOKE = re.compile(r'\s*<atem:function_calls>\s*<atem:invoke name="([^"]+)">(.*?)</atem:invoke>\s*</atem:function_calls>\s*',re.S)
PARAM = re.compile(r'\s*<atem:parameter name="([^"]+)">(.*?)</atem:parameter>',re.S)

def arguments(name, body, schema):
    # Match only one complete call. Code, including < and &, is literal text.
    match = INVOKE.fullmatch(body)
    if not match or html.unescape(match[1])!=name:
        raise ValueError("malformed tool envelope")
    raw, args = match[2], {}
    props = schema.get("properties",{})
    while raw.strip():
        part = PARAM.match(raw)
        if not part or '<atem:' in part[2] or '</atem:' in part[2]:
            raise ValueError("malformed tool parameter")
        k, v = html.unescape(part[1]),part[2]
        if k in args or (k not in props and not schema.get("additionalProperties",False)):
            raise ValueError("unexpected tool parameter")
        field = props.get(k,{})
        kind = field.get("type")
        if isinstance(kind,list):
            kind = next((x for x in kind if x!="null"),None)
        if kind in ("integer","number","boolean","object","array","null"):
            v = json.loads(v)
            expected = dict(integer=(int,),number=(int,float),boolean=(bool,),object=(dict,),
                            array=(list,),null=(type(None),))
            if type(v) not in expected[kind]:
                raise ValueError("wrong tool parameter type")
        args[k]=v
        raw=raw[part.end():]
    if not set(schema.get("required",[])).issubset(args):
        raise ValueError("missing tool parameter")
    return json.dumps(args,ensure_ascii=False,separators=(',',':'),allow_nan=False)

class Answer:
    """Emit visible text incrementally. Hold every tool until the turn closes."""
    def __init__(self,tok,schemas):
        self.tok,self.schemas = tok,schemas
        self.header=[]
        self.channel=None
        self.body=[]
        self.calls=[]
        self.text=[]
        self.finished=False
        self.first=True

    def push(self,t):
        if self.finished:
            raise ValueError("token after end")
        if self.channel is None:
            if t!=200023:
                if len(self.header)>128 or t>=200000 and not (t==200022 and not self.first and not self.header):
                    raise ValueError("invalid recipient header")
                self.header.append(t)
                return
            prefix=" to=" if self.first else "<|start|>assistant to="
            h=self.tok.decode(self.header,skip_special_tokens=False)
            if not h.startswith(prefix):
                raise ValueError("invalid assistant header")
            self.channel=h[len(prefix):].strip()
            if self.channel not in ("self","user","commentary") and self.channel not in self.schemas:
                raise ValueError("unavailable tool")
            self.first=False
            self.header=[]
            self.stream=DecodeStream(skip_special_tokens=False)
            return
        if t in (200007,200008,200001):
            if self.channel in self.schemas:
                body=self.tok.decode(self.body,skip_special_tokens=False)
                self.calls.append(dict(name=self.channel.removeprefix('functions.'),arguments=arguments(
                    self.channel,body,self.schemas[self.channel])))
            self.finished=t!=200007
            if self.finished and (self.channel=="self" or not (self.calls or self.text)):
                raise ValueError("no complete public response")
            self.channel=None
            self.body=[]
            return
        if t>=200000:
            raise ValueError("unexpected control token")
        if self.channel in ("user","commentary"):
            chunk=self.stream.step(self.tok,t)
            if chunk:
                self.text.append(chunk)
                return chunk
        elif self.channel!="self":
            self.body.append(t)
