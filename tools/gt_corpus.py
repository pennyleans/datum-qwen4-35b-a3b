#!/usr/bin/env python3
"""Calibration ids for the edition 3 converter (spec 6.1 pass 1, 6.2 rule 5).
usage: gt_corpus.py --model PART1.gguf --tok BUILD/tok --out DIR [--manifest tools/gt_corpus.json]
                    [--seq 2048] [--n 256] [--first 64] [--cache DIR]
Every source in the manifest is a file of a public repository at a pinned commit, with a license that
allows this use (MIT, Apache-2.0, BSD-3-Clause, PSF-2.0, CC0-1.0) and its SHA-256; a file that does not
match is refused. Each file is fetched from raw.githubusercontent.com, its text taken (for a .po file,
its translated strings), and tokenized with the model's own tokenizer (tok ... cases). Each category is a
stream of documents (the first 24 KiB of a longer file) ended by the end token, cut into sequences of SEQ: code 40 %, math and algorithms
30 %, prose in English, French and Japanese 30 %. Sequences of the three are interleaved, so any first
part keeps the mix. Writes DIR/calib.ids (N x SEQ ids), DIR/calib-first.ids (the first FIRST sequences)
and DIR/corpus.json (sources, licenses, hashes, token counts, and the SHA-256 of both id files).
The text stays in DIR/cache and out of any repository: only the manifest is public.
The scoring texts of G0 and G3 (fixtures/p1.ids, the code suites) are not sources here."""
import argparse, ast, hashlib, json, os, struct, subprocess, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_lite as G

SHARE = (("code", 0.4), ("math", 0.3), ("prose", 0.3))
CAP = 24576            # bytes taken from one file at most, so no single file fills a category


def fetch(repo, commit, path, sha, cache):
    p = os.path.join(cache, repo.replace("/", "_"), commit, path)
    if os.path.exists(p):
        b = open(p, "rb").read()
    else:
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
        b = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "datum-gt-corpus"}), timeout=60).read()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(b)
    if hashlib.sha256(b).hexdigest() != sha:
        sys.exit(f"refused: {repo}@{commit}:{path} does not match its SHA-256")
    return b


def po_text(b):
    """the msgstr strings of a gettext file, one paragraph each"""
    out, cur, on = [], [], False
    for line in b.decode("utf-8").splitlines():
        if line.startswith("msgstr "):
            on = True; cur = [ast.literal_eval(line[7:])]
        elif on and line.startswith('"'):
            cur.append(ast.literal_eval(line))
        else:
            if on and "".join(cur).strip(): out.append("".join(cur))
            on = False
    if on and "".join(cur).strip(): out.append("".join(cur))
    return "\n\n".join(out[1:]).encode("utf-8")       # the first is the file header


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tok", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "gt_corpus.json"))
    ap.add_argument("--seq", type=int, default=2048); ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--first", type=int, default=64); ap.add_argument("--cache")
    a = ap.parse_args()
    cache = a.cache or os.path.join(a.out, "cache")
    os.makedirs(a.out, exist_ok=True)
    kv = {k: v for k, _, v in G.read(a.model)[0]}
    eos = int(kv["tokenizer.ggml.eos_token_id"])
    man = json.load(open(a.manifest))
    # documents, round robin over the sources of a category so each source contributes early
    docs = {c: [] for c, _ in SHARE}
    for c, _ in SHARE:
        lists = []
        for s in man:
            if s["category"] != c: continue
            lists.append([(s, f) for f in s["files"]])
        for i in range(max(len(x) for x in lists)):
            for x in lists:
                if i < len(x): docs[c].append(x[i])
    need = {}; left = a.n
    for c, sh in SHARE[:-1]: need[c] = round(a.n * sh); left -= need[c]
    need[SHARE[-1][0]] = left
    # fetch in order until the text surely holds enough tokens (6 bytes a token is more than any of these uses)
    texts = {c: [] for c in docs}
    for c in docs:
        got = 0
        for s, f in docs[c]:
            if got >= need[c] * a.seq * 6: break
            b = fetch(s["repo"], s["commit"], f["path"], f["sha256"], cache)
            b = po_text(b) if s["extract"] == "po" else b
            if len(b) > CAP: b = b[:b.rfind(b"\n", 0, CAP) + 1 or CAP]      # the head of a long file, whole lines
            texts[c].append(b); got += len(b)
        docs[c] = docs[c][:len(texts[c])]
        print(f"{c}: {len(texts[c])} documents fetched and checked, {got} bytes", file=sys.stderr)
    # tokenize every document of a category in one tok process (cases: length, bytes)
    streams, used = {}, []
    for c in docs:
        cf = os.path.join(a.out, f"cases-{c}.bin")
        with open(cf, "wb") as f:
            for b in texts[c]: f.write(struct.pack("<I", len(b)) + b)
        lines = subprocess.run([a.tok, a.model, "cases", cf, "0", "0"], stdout=subprocess.PIPE, check=True).stdout.decode().splitlines()
        os.remove(cf)
        if len(lines) != len(texts[c]): sys.exit(f"refused: tok gave {len(lines)} lines for {len(texts[c])} documents")
        st = []
        for (s, f), ln in zip(docs[c], lines):
            ids = [int(x) for x in ln.split()] + [eos]
            used.append(dict(repo=s["repo"], commit=s["commit"], path=f["path"], license=s["license"], category=c,
                             sha256=f["sha256"], tokens=len(ids), taken=min(len(ids), max(0, need[c] * a.seq - len(st)))))
            st.extend(ids)
            if len(st) >= need[c] * a.seq: break
        if len(st) < need[c] * a.seq: sys.exit(f"refused: {c} has {len(st)} tokens, needs {need[c] * a.seq}")
        streams[c] = [st[i * a.seq:(i + 1) * a.seq] for i in range(need[c])]
        print(f"{c}: {need[c]} sequences", file=sys.stderr)
    # interleave by share: at each step the category furthest behind its share
    order, took = [], {c: 0 for c in streams}
    for i in range(a.n):
        c = max(streams, key=lambda c: (need[c] / a.n * (i + 1) - took[c], -list(streams).index(c)))
        order.append(streams[c][took[c]]); took[c] += 1
    def write(path, seqs):
        with open(path, "w") as f:
            for q in seqs: f.write(" ".join(map(str, q)) + "\n")
        return hashlib.sha256(open(path, "rb").read()).hexdigest()
    h_all = write(os.path.join(a.out, "calib.ids"), order)
    h_first = write(os.path.join(a.out, "calib-first.ids"), order[:a.first])
    rep = dict(seq=a.seq, sequences=a.n, first=a.first, eos=eos, shares=dict(SHARE),
               calib_ids_sha256=h_all, calib_first_ids_sha256=h_first,
               manifest_sha256=hashlib.sha256(open(a.manifest, "rb").read()).hexdigest(),
               sources=[u for u in used if u["taken"]])
    json.dump(rep, open(os.path.join(a.out, "corpus.json"), "w"), indent=1)
    print(f"calib.ids {h_all}\ncalib-first.ids {h_first}", file=sys.stderr)


if __name__ == "__main__":
    main()
