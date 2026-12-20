"""Single-turn text bridge for the pinned Muse Glimmer 1.5 INT4 release."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from jinja2 import TemplateError, nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

PINS = Path(__file__).resolve().parents[1] / "pins.json"


class Generation(Extension):
    """Render the Transformers generation block without tracking assistant spans."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def checked(model, name, files):
    data = (model / name).read_bytes()
    item = files[name]
    if len(item["digest"]) == 40:
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data)
    else:
        digest = hashlib.sha256(data)
    if len(data) != item["bytes"] or digest.hexdigest() != item["digest"]:
        raise ValueError(f"{name} does not match {PINS.name}")
    return data


def raise_exception(message):
    raise TemplateError(message)


def encode_prompt(model, prompt, effort, current_date):
    files = json.loads(PINS.read_bytes())["files"]
    config = json.loads(checked(model, "tokenizer_config.json", files))
    generation = json.loads(checked(model, "generation_config.json", files))
    source = checked(model, "chat_template.jinja", files).decode("utf-8")
    tokenizer = Tokenizer.from_buffer(checked(model, "tokenizer.json", files))
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"]
    )
    env.globals["raise_exception"] = raise_exception
    text = env.from_string(source).render(
        messages=[{"role": "user", "content": prompt}],
        bos_token=config["bos_token"],
        add_generation_prompt=True,
        reasoning_effort=effort,
        current_date=current_date,
    )
    # The template inserts the BOS itself.
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if ids[0] != generation["bos_token_id"] or len(ids) > config["model_max_length"]:
        raise ValueError("invalid prompt prefix or length")
    return tokenizer, ids, generation["eos_token_id"]


def decode_generated(tokenizer, raw, limit, stops):
    fields = raw.split()
    if not fields or len(fields) > limit or not all(s.isdigit() for s in fields):
        raise ValueError("expected one to --tokens decimal IDs on runtime stdout")
    ids = list(map(int, fields))
    if max(ids) >= tokenizer.get_vocab_size():
        raise ValueError("runtime emitted an unknown token ID")
    if any(i in stops for i in ids[:-1]):
        raise ValueError("runtime emitted IDs after a terminal token")
    return tokenizer.decode(ids, skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--runtime")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--ids-only", action="store_true", help="print the prompt IDs and exit")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--current-date", type=date.fromisoformat, metavar="YYYY-MM-DD")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="runtime arguments after --")
    args = parser.parse_args()
    if not args.ids_only and not args.runtime:
        parser.error("--runtime is required unless using --ids-only")
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    if any(flag.split("=", 1)[0] in ("--model", "--tokens") for flag in extra):
        parser.error("duplicate runtime model or token limit")
    tokenizer, ids, stops = encode_prompt(
        args.model, args.prompt, args.reasoning_effort, args.current_date
    )
    line = " ".join(map(str, ids)) + "\n"
    if args.ids_only:
        sys.stdout.write(line)
        return 0
    result = subprocess.run(
        [args.runtime, "--model", args.model, "--tokens", str(args.tokens), *extra],
        input=line.encode("ascii"), stdout=subprocess.PIPE,
    )
    if result.returncode:
        return result.returncode if result.returncode > 0 else 128 - result.returncode
    text = decode_generated(tokenizer, result.stdout, args.tokens, stops)
    sys.stdout.buffer.write(text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, TemplateError) as exc:
        sys.exit(f"glimmer chat: {exc}")
