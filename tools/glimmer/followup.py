"""Ask an independent follow-up from a Glimmer prefix and its recorded first reply."""
import argparse
from pathlib import Path
import subprocess
import sys

from ask import encode_prompt, final
from compare_prefill import parse, check, digest


def extend(prefix, reply, question, tokenizer):
    check(bool(prefix) and prefix[-2:] == [200022, 140680], 'expected a pending assistant turn')
    check(bool(question.strip()), 'empty question')
    body = tokenizer.encode(question, add_special_tokens=False).ids
    check(bool(body) and all(0 <= token < 200000 for token in body), 'text only')
    stop = next((i for i, token in enumerate(reply) if token in (200008, 200001)), None)
    check(stop is not None and reply[stop] == 200008, 'need a completed assistant turn')
    reply = reply[:stop+1]
    final(reply, tokenizer)
    # Pinned Glimmer text template. Discard any forced timing tail.
    return prefix + reply + [200022, 1556, 200023] + body + [200008, 200022, 140680]


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ('model', 'prefix', 'reply', 'snapshot'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--runtime', type=Path, default=Path(__file__).parent/'build/prefix')
    p.add_argument('--ctx', type=int, default=131072)
    p.add_argument('--tokens', type=int, default=96)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('question', nargs='+')
    a = p.parse_args()
    check(1 <= a.tokens <= a.ctx <= 131072 and 1 <= a.batch <= 128, 'invalid context, limit or batch')
    prefix, = parse(a.prefix)
    reply, = parse(a.reply)
    digest(prefix)
    digest(reply)
    tok, _, _ = encode_prompt(a.model, 'text', 'low', None)
    rows = [extend(prefix, reply, question, tok) for question in a.question]
    for row in rows:
        check(len(row)+a.tokens-1 <= a.ctx, f'{len(row)} tokens. Reduce --tokens or shorten the question.')
    result = subprocess.run([str(a.runtime.resolve()), 'restore', str(a.snapshot),
                             '--model', str(a.model), '--ctx', str(a.ctx),
                             '--batch', str(a.batch), '--tokens', str(a.tokens)],
                            input=''.join(' '.join(map(str, x))+'\n' for x in rows),
                            stdout=subprocess.PIPE, text=True, check=True)
    replies = result.stdout.splitlines()
    check(len(replies) == len(rows), 'reply count changed')
    for line in replies:
        ids = list(map(int, line.split()))
        check(len(ids) <= a.tokens, 'reply exceeded limit')
        print(final(ids, tok))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        sys.exit(f'followup: {e}')
