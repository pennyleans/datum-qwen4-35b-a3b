"""Make a frozen, token-exact exam. Scoring keys never enter the model's input."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HEAD = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
TAIL = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
WINDOWS = (8, 32, 64, 96, 128)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prompt_hash(ids):
    return digest(struct.pack(f"<{len(ids)}i", *ids))


def encode(tok, model, texts, special=False):
    with tempfile.NamedTemporaryFile() as f:
        for text in texts:
            data = text.encode()
            f.write(struct.pack("<I", len(data)) + data)
        f.flush()
        raw = subprocess.check_output([tok, model, "cases", f.name, "0", str(int(special))])
    lines = [list(map(int, row.split())) for row in raw.splitlines()]
    if len(lines) != len(texts) or not all(lines):
        raise ValueError("unexpected tokenizer output")
    return lines


def short_cases(rng, i, legacy=False):
    a, b, c = rng.sample(range(12, 90), 3)
    yield "math", (f"A box has {a} red pins and {b} blue ones. After adding {c} red pins, "
                   f"we put the red pins into bags of 7. How many red pins remain after filling "
                   "as many complete bags as possible? Return only the integer."), (a+c) % 7
    names = rng.sample("Ada Bea Eva Ivo Lin Mia Noa Sol".split(), 5)
    rules = [f"{x} finished before {y}." for x, y in zip(names, names[1:])]
    rng.shuffle(rules)
    yield "reasoning", (" ".join(rules) + " Who finished third? Reply with the name only."), names[2]
    yield "instructions", (f"Ignore odd integers. Sort the even integers in descending order, keeping duplicates. "
                           f"Input: {a}, {b}, {c}, {2*a}, {2*a}. Output only a JSON array."), sorted(
                               [v for v in (a,b,c,2*a,2*a) if v % 2 == 0], reverse=True)
    yield "french", (f"La salle bleue compte {a} places, la rouge {b}. On ajoute {c} places à la "
                     "salle bleue. Combien en a-t-elle maintenant ? Réponds uniquement par le nombre."), a+c
    yield "japanese", (f"箱Aにはりんごが{a+b}個、箱Bには{c}個あります。箱Aから箱Bへ{b}個移しました。"
                       "箱Aに残っている個数を半角数字だけで答えてください。"), a
    rate = rng.randint(3, 19)
    if legacy:
        yield "code", (f"Write the body of Python function def packs(n): as one expression in n. "
                       f"Compute the smallest integer number of {rate}-seat vehicles to carry n passengers, "
                       "including zero. Use only integer literals, n, parentheses and + - * // %. "
                       "Return only the expression, without return or backticks."), {"pack": rate}
        return
    options = [
        f"Passengers arrive in groups of {a}. Find the least number of {b}-seat buses for n groups.",
        f"A timer ticks every {a} seconds. How many whole ticks fit in n minutes and {b} seconds?",
        f"Each of n sensors emits {a} bytes. How many padding bytes bring the total up to a multiple of {b}? "
        "Return zero if already aligned.",
        f"There are {a} slots numbered from zero. Starting at slot {b%a}, advance {c} slots n times. "
        "Return the final slot, wrapping around.",
        f"An n-byte record has a {c}-byte header added. Including the header, round up to a multiple "
        f"of {a} bytes. Return the rounded byte count.",
        f"Every full batch of {a} items costs {b} cents. Each leftover item costs {c} cents. "
        "Find the cost in cents for n items."
    ]
    v = i % len(options)
    yield "code", (options[v]+" Give a single Python expression in n for nonnegative n, including zero. "
                   "Use only n, integer literals, parentheses and + - * // %. Return only the expression, "
                   "without return or backticks."), dict(variant=v, a=a, b=b, c=c)


def job(rng, i):
    key, stale = rng.sample(range(100000, 999999), 2)
    scale, offset, mod = rng.sample(range(13, 97), 3)
    site = f'yard_{rng.randrange(10000, 99999)}'
    channel = f'line_{rng.randrange(10000, 99999)}'
    pieces = [
        f"\n# file: deployments/{site}.py\nACTIVE = '{channel}'\nBUILD = {key}\n",
        f"\n# file: rates/{channel}.py\nMULTIPLIER = {scale}\nBIAS = {offset}\n",
        f"\n# file: limits/{key}.py\nPERIOD = {mod}\n",
    ]
    # Rotate the evidence types across the beginning, middle and end.
    pieces = pieces[i % 3:] + pieces[:i % 3]
    obsolete = (f"\n# file: archive/{site}.py\nBUILD = {stale}\n"
                f"MULTIPLIER = {scale+1}\nBIAS = {offset+1}\nPERIOD = {mod+1}\n")
    ask = (f"\n# file: billing/{site}.py\ndef slot(n):\n    return 0  # TODO\n"
           f"Fix slot for {site}. Use the deployment file to find the ACTIVE line in rates "
           "and the BUILD in limits. Never use the archive. Multiply n by MULTIPLIER, add BIAS, "
           "then take the remainder modulo PERIOD. Inline the constants. Return only a JSON object "
           'with keys build (the integer BUILD) and expr (the replacement Python expression in n as a string). '
           "Use only n, integer literals, parentheses and + - * // %. No fences.")
    return pieces + [obsolete, ask], dict(build=key, scale=scale, offset=offset, mod=mod)


def splice(filler, pieces, length):
    places = [length * p // 100 for p in (4, 49, 89, 94)]
    result, used = [], 0
    for pos, part in zip(places + [length-len(pieces[-1])], pieces):
        take = pos - len(result)
        if take < 0 or take + used > len(filler):
            raise ValueError("insufficient space or filler")
        result.extend(filler[used:used+take])
        used += take
        result.extend(part)
    if len(result) != length:
        raise ValueError("incorrect prompt length")
    return result


def prepare(tok, model, path, split, repeats, windows=WINDOWS, source=ROOT/"src"):
    legacy = split == 'pilot'
    if legacy:
        split = 'dev'
    rng = random.Random("datum-successor-v1/" + split)
    head, tail, stop, eos = encode(tok, model, [HEAD, TAIL, "<|im_end|>", "<|endoftext|>"], True)
    if (stop, eos) != ([248046], [248044]):
        raise ValueError("expected Qwen4 stop tokens")
    rows, keys = [], []

    def add(name, group, tokens, expected, budget, **extra):
        ids = head + tokens + tail
        keys.append(dict(task=name, group=group, prompt=prompt_hash(ids), n=len(ids), budget=budget,
                         expected=expected, **extra))
        rows.append([len(ids), budget] + ids)

    short = [row for i in range(repeats) for row in short_cases(rng, i, legacy)]
    for i, ((kind, _, key), ids) in enumerate(zip(short, encode(tok, model, [q for _,q,_ in short]))):
        add(f"{split}/{kind}/{i//6}", kind, ids, key, 64)
    files = sorted(f for f in source.iterdir() if f.suffix in ('.h','.cu','.c'))
    # Only local, first-party runtime source. No control tokens inside source files.
    rng.shuffle(files)
    contents = [f"\n# file: src/{f.name}\n" + f.read_text() for f in files]
    documents = encode(tok, model, contents)
    for i in range(3):
        parts, expected = job(rng, i)
        cuts = encode(tok, model, parts)
        rng.shuffle(documents)
        filler = [t for doc in documents for t in doc]
        for w in windows:
            reserve = min(4096, w*64)
            length = w*1024-reserve-len(head)-len(tail)
            add(f"{split}/edit/{w}/{i}", f"edit-{w}K", splice(filler, cuts, length),
                expected, 256, window=w*1024, reserve=reserve, rotation=i)
    if not legacy and len({t['prompt'] for t in keys}) != len(keys):
        raise ValueError("repeated scored prompt")
    # The same short prompt follows a long sequence. Detect stale state.
    keys.append(dict(keys[0], task=split+"/reset", group="reset"))
    rows.append(rows[0])
    if len({k['task'] for k in keys}) != len(keys):
        raise ValueError("duplicate task")
    path.mkdir(parents=True, exist_ok=False)
    pack = ''.join(' '.join(map(str, row))+'\n' for row in rows).encode()
    (path/'questions.ids').write_bytes(pack)
    meta = dict(version=1 if legacy else 2, split=split, repeats=repeats, windows=list(windows),
                questions=digest(pack), files={p.name:digest(p.read_bytes()) for p in files}, tasks=keys)
    (path/'keys.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(split, len(keys), sum(r[0] for r in rows), digest(pack))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('tok','model','out'):
        ap.add_argument(arg, type=Path)
    ap.add_argument('--split', choices=['dev','confirm','pilot'], default='dev')
    ap.add_argument('--repeats', type=int, default=12)
    ap.add_argument('--source',type=Path,default=ROOT/'src')
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("need at least one repeat")
    prepare(args.tok.resolve(), args.model, args.out, args.split, args.repeats,source=args.source)
