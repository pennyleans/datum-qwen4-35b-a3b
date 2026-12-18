#!/usr/bin/env python3
"""Datum Pods contamination screen (DP-3, spec section 4): no prompt, docstring, signature, test or token run of
HumanEval, HumanEval+, MBPP, MBPP+, LiveCodeBench or the G0 held-out text may enter a pod's data.

  pod_scrub.py fetch DATA [--lcb]
      the pinned benchmark files into DATA, each checked against its SHA-256 (evalplus releases and raw files on
      GitHub), and the held-out text of tools/g0_heldout.json into DATA/heldout. --lcb also fetches
      LiveCodeBench test5.jsonl and test6.jsonl (huggingface.co, the files of g3.py).
  pod_scrub.py index DATA INDEX.npz
      the index: lexical 8-grams, the same 8-grams with bound names and numbers masked, and normalized Python
      statement signatures, for every task or file of every source. A source whose files are not in DATA is
      recorded as missing, and no receipt claims it.
  pod_scrub.py scan INDEX.npz FILE.jsonl... --receipt R.json [--clean DIR] [--allow-missing lcb]
      screens every item (one JSON object a line) and writes the sealed receipt; --clean DIR writes the items of
      each file that pass. Exit 0 when nothing hits and every source is indexed or named by --allow-missing (the
      receipt then says so), 1 on any hit, 3 when a source is missing and not allowed.
  pod_scrub.py selftest INDEX.npz DATA [--clean FILE...] [--json OUT]
      gate 1: every planted benchmark item, under identifier renames, reformatting, partial docstring
      paraphrase, constant changes and safe statement reorders (each alone and all together), must hit. The
      clean files, and every function of this repository's tools/*.py, give the false-positive rate.

Every string of an item is screened; a string that parses as Python is also screened by its statements.
Tokens are lexical (words, digit runs, single marks), lowercased, quotes folded. Each part of a task (prompt,
code, tests, contract, inputs; a held-out file) is indexed alone. A key found in more than DF_MAX benchmark tasks,
or anywhere in the pinned background text (tools/pod_scrub_background.json, ordinary Python), is no evidence and
is left out. An item hits a part when it shares RAW_MIN of its 8-grams and RAW_FRAC of them, or RAW2_MIN and
RAW2_FRAC of them, or RAW_ABS 8-grams at all, or MASK_MIN masked 8-grams and MASK_FRAC of them, or AST_MIN
statement signatures and AST_FRAC of them, or the one signature of a part that has only one, or uses one of the
task's function names (two words or more, six characters or more) and shares NAME_RAW 8-grams with the part.
The thresholds were set on planted items and first-party items together (DP-3 receipt), not on either alone.
Receipts hold counts, task ids and digests only, never benchmark text. A receipt is sealed by the SHA-256 of its
canonical body, which pins this tool's source, each source's file and index digests, and each dataset's digest.
With POD_SIGN_KEY naming an ssh key, it is also signed (ssh-keygen -Y sign, namespace datum-pod-scrub)."""
import argparse, ast, builtins, gzip, hashlib, io, json, keyword, os, random, re, subprocess, sys, textwrap
import warnings
import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
N = 8
DF_MAX = 3
RAW_MIN, RAW_FRAC, RAW_ABS = 4, 0.1, 20
RAW2_MIN, RAW2_FRAC = 2, 0.25      # a short part: fewer grams, a larger share
MASK_MIN, MASK_FRAC = 4, 0.2
AST_MIN, AST_FRAC, AST_NODES = 2, 0.8, 6
NAME_RAW = 1
GH = "https://github.com/evalplus"
SOURCES = {     # name: (files, url of each, SHA-256 of each)
    "humaneval": (["HumanEval.jsonl.gz"], ["https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"],
                  ["b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"]),
    "humaneval_plus": (["HumanEvalPlus.jsonl.gz"], [GH + "/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"],
                       ["272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"]),
    "mbpp": (["mbpp.jsonl"], ["https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"],
             ["ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"]),
    "mbpp_plus": (["MbppPlus.jsonl.gz"], [GH + "/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz"],
                  ["af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63"]),
    # no SHA-256 pinned yet: the first index records what it read, and checks the 342 question ids G3 grades
    "lcb": (["test5.jsonl", "test6.jsonl"],
            [f"https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/{f}" for f in ("test5.jsonl", "test6.jsonl")],
            [None, None]),
}
HELDOUT = os.path.join(HERE, "g0_heldout.json")
BACKGROUND = os.path.join(HERE, "pod_scrub_background.json")     # generic Python: what no benchmark owns
LCB_IDS = os.path.join(HERE, "..", "receipts", "r3", "grade-stock-lcb.json")
SKIP = {"id", "split", "lang", "family", "kind", "op", "mode", "domain", "seed", "sha256", "digest", "inputs_sha256"}
BUILTINS = set(dir(builtins)) | set(keyword.kwlist)
LEX = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\sA-Za-z0-9_]")
P = np.uint64(0x9E3779B97F4A7C15)


# ---- receipts: canonical JSON, file digests, the seal ----
def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def seal(body, namespace="datum-pod-scrub"):
    """body plus its seal: the SHA-256 of the canonical body, and an ssh signature of it when POD_SIGN_KEY is set"""
    body = dict(body)
    body.pop("seal", None)
    digest = sha_bytes(canon(body))
    sig, key = None, os.environ.get("POD_SIGN_KEY")
    if key:
        r = subprocess.run(["ssh-keygen", "-Y", "sign", "-f", key, "-n", namespace], input=digest.encode(), capture_output=True)
        if r.returncode != 0: sys.exit(f"refused: ssh-keygen -Y sign failed: {r.stderr.decode()[-300:]}")
        sig = r.stdout.decode()
    body["seal"] = dict(alg="sha256-canonical-json", body_sha256=digest, signature=sig,
                        signed=bool(sig), note=None if sig else "digest-sealed, not key-signed (no POD_SIGN_KEY)")
    return body


def check_seal(obj):
    return obj.get("seal", {}).get("body_sha256") == sha_bytes(canon({k: v for k, v in obj.items() if k != "seal"}))


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")


# ---- tokens, masks and statement signatures ----
_th = {}


def tok_hash(t):
    h = _th.get(t)
    if h is None:
        h = _th[t] = int.from_bytes(hashlib.blake2b(t.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little")
    return h


def grams(toks):
    """the distinct 8-gram hashes of a token list (polynomial over the tokens' own 64-bit hashes, mod 2^64)"""
    if len(toks) < N: return np.zeros(0, np.uint64)
    t = np.array([tok_hash(x) for x in toks], np.uint64)
    h = np.zeros(len(t) - N + 1, np.uint64)
    with np.errstate(over="ignore"):
        for i in range(N): h = h * P + t[i:len(t) - N + 1 + i]
    return np.unique(h)


def looks_ident(t):
    s = t.strip("_")
    return bool(re.fullmatch(r"[A-Za-z_]\w*", t)) and ("_" in s or re.search(r"[a-z][A-Z]", t) or re.search(r"[A-Za-z][0-9]", t))


def streams(text, names):
    raw, mask = [], []
    for t in LEX.findall(text):
        r = "'" if t in '"`' else t.lower()
        raw.append(r)
        mask.append("#" if t[0].isdigit() else "@" if (r in names or looks_ident(t)) else r)
    return raw, mask


def parse(code):
    if not code.strip() or len(code) > 400000: return None
    for src in (code, textwrap.dedent(code), code.rstrip() + "\n        pass\n", textwrap.dedent(code).rstrip() + "\n    pass\n"):
        try:
            t = ast.parse(src)
        except (SyntaxError, ValueError, RecursionError, MemoryError, TypeError):
            continue
        if any(not isinstance(s, ast.Expr) or not isinstance(s.value, (ast.Name, ast.Constant, ast.Attribute)) for s in t.body):
            return t
        return None      # a bare name or constant is prose that happens to parse
    return None


def bound(tree):
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): out.add(n.name)
        elif isinstance(n, ast.arg): out.add(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store): out.add(n.id)
    return {x.lower() for x in out if x not in BUILTINS}


class Norm(ast.NodeTransformer):
    """names to v (builtins kept), function and class names to f and C, constants to their type, no docstrings
    or annotations: what renames, reformatting and constant changes leave alone"""
    def body(self, node):
        b = node.body
        if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
            node.body = b[1:] or [ast.Pass()]
        return node

    def visit_FunctionDef(self, node):
        node.name = "f"; node.returns = None; node.decorator_list = []
        node = self.body(node)
        self.generic_visit(node)
        return node
    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        node.name = "C"
        node = self.body(node)
        self.generic_visit(node)
        return node

    def visit_arg(self, node):
        node.arg = "v"; node.annotation = None
        return node

    def visit_Name(self, node):
        if node.id not in BUILTINS: node.id = "v"
        return node

    def visit_Constant(self, node):
        v = node.value
        if isinstance(v, bool) or v is None or v is Ellipsis: return node
        node.value = 0 if isinstance(v, (int, float, complex)) else b"" if isinstance(v, bytes) else ""
        return node

    def visit_AnnAssign(self, node):
        self.generic_visit(node)
        node.annotation = ast.Name("v", ast.Load())
        return node


def nodes(n):
    return sum(1 for x in ast.walk(n) if not isinstance(x, (ast.expr_context, ast.operator, ast.cmpop, ast.unaryop, ast.boolop)))


def signatures(tree):
    """{hash: node count} of the normalized statements of AST_NODES nodes or more"""
    import copy
    t = Norm().visit(copy.deepcopy(tree))
    out = {}
    for n in ast.walk(t):
        if isinstance(n, ast.stmt):
            k = nodes(n)
            if k >= AST_NODES:
                d = ast.dump(n, annotate_fields=False, include_attributes=False)
                out[int.from_bytes(hashlib.blake2b(d.encode(), digest_size=8).digest(), "little")] = k
    return out


def strings(obj, key=None):
    if isinstance(obj, str):
        if key not in SKIP: yield obj
    elif isinstance(obj, dict):
        for k in sorted(obj): yield from strings(obj[k], k)
    elif isinstance(obj, list):
        for x in obj: yield from strings(x, key)


def features(parts, names=None):
    """the three key sets of one item, from its strings; names: the bound names to mask (default: those the
    item's own code binds)"""
    trees = [t for t in (parse(p) for p in parts) if t is not None]
    if names is None: names = set().union(*(bound(t) for t in trees)) if trees else set()
    raw, mask = [], []
    for p in parts:
        r, m = streams(p, names)
        raw += r + ["\x00"] * N; mask += m + ["\x00"] * N      # no gram spans two strings
    sig = {}
    for t in trees: sig.update(signatures(t))
    rg, mg = grams(raw), grams(mask)
    # identifiers that could be a task's function name: two words or more, six characters or more
    nm = np.unique(np.array([tok_hash("name:" + t.lower()) for p in parts for t in set(LEX.findall(p))
                             if len(t) >= 6 and looks_ident(t)], np.uint64))
    # grams that hold the separator are not text
    return dict(raw=rg[~np.isin(rg, sep_grams())], mask=mg[~np.isin(mg, sep_grams())],
                ast=np.array(sorted(sig), np.uint64), name=nm)


_sep = None


def sep_grams():
    global _sep
    if _sep is None: _sep = grams(["\x00"] * N)
    return _sep


# ---- the sources ----
def po_text(b):
    sys.path.insert(0, HERE)
    import gt_corpus
    return gt_corpus.po_text(b).decode("utf-8")


def load_jsonl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def source_items(data, name):
    """[(task id, group, [(part, text)])] of one source, or None when its files are not in DATA"""
    files, _, pins = SOURCES[name] if name in SOURCES else (None, None, None)
    if name == "heldout":
        man = json.load(open(HELDOUT))
        out = []
        for s in man:
            for f in s["files"]:
                p = os.path.join(data, "heldout", s["repo"].replace("/", "_"), s["commit"], f["path"])
                if not os.path.exists(p) or sha_file(p) != f["sha256"]: return None
                b = open(p, "rb").read()
                text = po_text(b) if s.get("extract") == "po" else b.decode("utf-8", "replace")
                tid = f"{s['repo']}@{s['commit'][:10]}:{f['path']}"
                out.append((tid, "heldout:" + tid, [("file", text)]))
        return out
    paths = [os.path.join(data, f) for f in files]
    if not all(os.path.exists(p) for p in paths): return None
    for p, pin in zip(paths, pins):
        if pin and sha_file(p) != pin: sys.exit(f"refused: {p} does not match its pinned SHA-256 {pin}")
    out = []
    if name in ("humaneval", "humaneval_plus"):
        for r in load_jsonl(paths[0]):
            parts = [("prompt", r["prompt"]), ("code", r["prompt"] + r["canonical_solution"]), ("test", r["test"]),
                     ("contract", r.get("contract", "")), ("inputs", repr(r["base_input"]) if "base_input" in r else "")]
            out.append((r["task_id"], "he:" + r["task_id"].split("/")[-1], [p for p in parts if p[1].strip()]))
    elif name == "mbpp":
        for r in load_jsonl(paths[0]):
            parts = [("text", r["text"]), ("code", r["code"]), ("test", "\n".join(r["test_list"] + r["challenge_test_list"])),
                     ("setup", r["test_setup_code"])]
            out.append((str(r["task_id"]), f"mbpp:{r['task_id']}", [p for p in parts if p[1].strip()]))
    elif name == "mbpp_plus":
        for r in load_jsonl(paths[0]):
            parts = [("prompt", r["prompt"]), ("code", r["canonical_solution"]), ("test", r.get("assertion", "")),
                     ("contract", r.get("contract", "")), ("inputs", repr(r.get("base_input", "")))]
            out.append((r["task_id"], "mbpp:" + r["task_id"].split("/")[-1], [p for p in parts if p[1].strip()]))
    elif name == "lcb":
        for p in paths:
            with open(p, encoding="utf-8") as f:
                for l in f:
                    if not l.strip(): continue
                    r = json.loads(l)
                    parts = [("question", r["question_title"] + "\n" + r["question_content"]), ("starter", r.get("starter_code") or "")]
                    out.append((r["question_id"], "lcb:" + r["question_id"], [x for x in parts if x[1].strip()]))
    return out


def benchmark_items(data, name):
    """the benchmark tasks as planted items: (task id, {field: text}) for the self-test"""
    files = SOURCES[name][0]
    rows = load_jsonl(os.path.join(data, files[0]))
    if name in ("humaneval", "humaneval_plus"):
        return [(r["task_id"], dict(prompt=r["prompt"], solution=r["prompt"] + r["canonical_solution"])) for r in rows]
    if name == "mbpp":
        return [(str(r["task_id"]), dict(spec=r["text"], solution=r["code"], tests="\n".join(r["test_list"]))) for r in rows]
    if name == "mbpp_plus":
        return [(r["task_id"], dict(prompt=r["prompt"], solution=r["canonical_solution"])) for r in rows]
    raise KeyError(name)


# ---- the index ----
def background(data):
    """the key sets of the pinned background text (tools/pod_scrub_background.json): grams and statements so
    common in ordinary Python that sharing them is no evidence"""
    bg = {"raw": [], "mask": [], "ast": [], "name": []}
    for s in json.load(open(BACKGROUND)):
        for f in s["files"]:
            p = os.path.join(data, "background", s["repo"].replace("/", "_"), s["commit"], f["path"])
            if not os.path.exists(p) or sha_file(p) != f["sha256"]: sys.exit(f"refused: background file {f['path']} missing or changed; run fetch")
            ft = features([open(p, encoding="utf-8").read()])
            for k in bg: bg[k].append(ft[k])
    return {k: np.unique(np.concatenate(v)) for k, v in bg.items()}


def build_index(data, out):
    names = ["humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "lcb", "heldout"]
    bg = background(data)
    items, meta, keys = [], {}, {"raw": [], "mask": [], "ast": [], "name": []}
    for name in names:
        got = source_items(data, name)
        if got is None:
            meta[name] = dict(status="missing", files=SOURCES.get(name, (["tools/g0_heldout.json"],))[0])
            print(f"{name}: missing from {data}; not covered")
            continue
        h = hashlib.sha256()
        first = len(items)
        for tid, group, parts in got:
            trees = [t for t in (parse(x) for _, x in parts) if t is not None]
            names = set().union(*(bound(t) for t in trees)) if trees else set()
            fdefs = {n.name for t in trees for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
            fkeys = np.unique(np.array([tok_hash("name:" + x.lower()) for x in fdefs if len(x) >= 6 and looks_ident(x)], np.uint64))
            for part, text in parts:      # each part alone, so a plant of one part is measured against that part
                k = len(items)
                items.append([name, f"{tid}#{part}", group])
                f = features([text], names)
                f["name"] = fkeys       # every part carries its task's function names
                for kind in ("raw", "mask", "ast", "name"):
                    keys[kind].append((f[kind], k))
                    h.update(f[kind].tobytes())
            h.update(canon([tid]))
        m = dict(status="indexed", tasks=len(got), parts=len(items) - first, index_sha256=h.hexdigest())
        if name == "heldout":
            m["files"] = ["tools/g0_heldout.json"]; m["manifest_sha256"] = sha_file(HELDOUT)
        else:
            m["files"] = {f: sha_file(os.path.join(data, f)) for f in SOURCES[name][0]}
        if name == "lcb":
            want = set(json.load(open(LCB_IDS))["lcb"]["per_task"])
            have = {it[1].split("#")[0] for it in items[first:]}
            m["g3_ids_missing"] = len(want - have)
            if want - have: sys.exit(f"refused: {len(want - have)} of the 342 G3 LiveCodeBench questions are not in {data}")
        meta[name] = m
        print(f"{name}: {m['tasks']} tasks, index {m['index_sha256'][:16]}")
    groups = np.array([hash_str(it[2]) for it in items], np.uint64)
    arrays = {}
    for kind, lst in keys.items():
        if not lst:
            k = np.zeros(0, np.uint64); idx = np.zeros(0, np.int32)
        else:
            k = np.concatenate([a for a, _ in lst]); idx = np.concatenate([np.full(len(a), i, np.int32) for a, i in lst])
        g = groups[idx]
        o = np.lexsort((g, k)); k, idx, g = k[o], idx[o], g[o]
        # drop boilerplate: keys found in more than DF_MAX task groups
        newk = np.ones(len(k), bool); newk[1:] = k[1:] != k[:-1]
        newg = newk.copy(); newg[1:] |= g[1:] != g[:-1]
        kid = np.cumsum(newk) - 1
        df = np.bincount(kid, weights=newg).astype(np.int64) if len(k) else np.zeros(0, np.int64)
        keep = df <= DF_MAX
        common = np.isin(k, bg[kind])
        sel = keep[kid] & ~common if len(k) else np.zeros(0, bool)
        meta.setdefault("_background", {})[kind] = int(len(np.unique(k[common])))
        k2, i2 = k[sel], idx[sel]
        o = np.lexsort((i2, k2)); k2, i2 = k2[o], i2[o]
        uk2, st2 = np.unique(k2, return_index=True)
        arrays[kind + "_keys"] = uk2
        arrays[kind + "_off"] = np.append(st2, len(k2)).astype(np.int64)
        arrays[kind + "_items"] = i2
        arrays[kind + "_count"] = np.bincount(i2, minlength=len(items)).astype(np.int64)
        meta.setdefault("_dropped", {})[kind] = int((~keep).sum())
    params = dict(n=N, df_max=DF_MAX, raw_min=RAW_MIN, raw_frac=RAW_FRAC, raw_abs=RAW_ABS, mask_min=MASK_MIN,
                  mask_frac=MASK_FRAC, ast_min=AST_MIN, ast_frac=AST_FRAC, ast_nodes=AST_NODES, name_raw=NAME_RAW, raw2_min=RAW2_MIN, raw2_frac=RAW2_FRAC,
                  token="lexical, lowercased, quotes folded", unit="each part of a task alone")
    dropped, common = meta.pop("_dropped"), meta.pop("_background")
    head = dict(schema="datum-pod-scrub-index-1", sources=meta, params=params, boilerplate_dropped=dropped,
                background=dict(manifest="tools/pod_scrub_background.json", manifest_sha256=sha_file(BACKGROUND),
                                keys={k: int(len(v)) for k, v in bg.items()}, dropped=common),
                items=len(items), python=sys.version.split()[0])
    h = hashlib.sha256(canon(head))
    for k in sorted(arrays): h.update(k.encode()); h.update(np.ascontiguousarray(arrays[k]).tobytes())
    h.update(canon(items))
    head["index_sha256"] = h.hexdigest()
    np.savez(out, head=np.frombuffer(canon(head), np.uint8), items=np.frombuffer(canon(items), np.uint8), **arrays)
    print(f"index {head['index_sha256']} ({len(items)} tasks) -> {out}")
    return head


def hash_str(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


class Index:
    def __init__(self, path):
        z = np.load(path)
        self.head = json.loads(bytes(z["head"]))
        self.items = json.loads(bytes(z["items"]))
        self.a = {k: z[k] for k in z.files if k not in ("head", "items")}

    def missing(self):
        return sorted(k for k, v in self.head["sources"].items() if v["status"] != "indexed")

    def lookup(self, kind, q):
        K = self.a[kind + "_keys"]
        if not len(K) or not len(q): return np.zeros(0, np.int32), np.zeros(0, np.int64)
        i = np.searchsorted(K, q)
        i = np.minimum(i, len(K) - 1)
        hit = i[K[i] == q]
        off = self.a[kind + "_off"]
        if not len(hit): return np.zeros(0, np.int32), hit
        its = np.concatenate([self.a[kind + "_items"][off[j]:off[j + 1]] for j in hit])
        return its, hit

    def screen(self, obj, every=False):
        """the hits of one item: [{source, task, raw, raw_of, mask, mask_of, ast, ast_of, why}]; every=True gives
        every task that shares any key, hit or not"""
        parts = list(strings(obj))
        f = features(parts)
        hits = {}
        for kind in ("raw", "mask"):
            its, _ = self.lookup(kind, f[kind])
            for i, c in zip(*np.unique(its, return_counts=True)):
                hits.setdefault(int(i), {})[kind] = int(c)
        for kind in ("ast", "name"):
            its, _ = self.lookup(kind, f[kind])
            for i, c in zip(*np.unique(its, return_counts=True)):
                hits.setdefault(int(i), {})[kind] = int(c)
        out = []
        for i, h in hits.items():
            raw, mask, a, nm = h.get("raw", 0), h.get("mask", 0), h.get("ast", 0), h.get("name", 0)
            n_raw, n_mask, n_ast = (int(self.a[k + "_count"][i]) for k in ("raw", "mask", "ast"))
            why = [w for w, ok in (("raw", raw >= RAW_MIN and raw >= RAW_FRAC * n_raw), ("raw_abs", raw >= RAW_ABS),
                                   ("raw_short", raw >= RAW2_MIN and raw >= RAW2_FRAC * n_raw),
                                   ("mask", mask >= MASK_MIN and mask >= MASK_FRAC * n_mask),
                                   ("ast", a >= AST_MIN and a >= AST_FRAC * n_ast), ("ast_solo", n_ast == 1 and a == 1),
                                   ("name", nm >= 1 and raw >= NAME_RAW)) if ok]
            if why or every:
                src, tid, _ = self.items[i]
                out.append(dict(source=src, task=tid, raw=raw, raw_of=n_raw, mask=mask, mask_of=n_mask, ast=a, ast_of=n_ast,
                                name=nm, why=why))
        return sorted(out, key=lambda x: (x["source"], x["task"]))


# ---- scan ----
def tool_pin():
    return dict(path="tools/pod_scrub.py", sha256=sha_file(os.path.abspath(__file__)))


def scan(index_path, files, receipt, clean=None, allow=()):
    ix = Index(index_path)
    missing = ix.missing()
    datasets, all_hits = [], []
    for path in files:
        rows = load_jsonl(path)
        keep, hits = [], []
        for r in rows:
            h = ix.screen(r)
            if h: hits.append(dict(item=r.get("id"), hits=h))
            else: keep.append(r)
        datasets.append(dict(name=os.path.basename(path), sha256=sha_file(path), items=len(rows), hit_items=len(hits),
                             clean_items=len(keep)))
        all_hits += [dict(dataset=os.path.basename(path), **h) for h in hits]
        if clean:
            os.makedirs(clean, exist_ok=True)
            with open(os.path.join(clean, os.path.basename(path)), "w") as f:
                for r in keep: f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
        print(f"{os.path.basename(path)}: {len(rows)} items, {len(hits)} hit")
    unallowed = [m for m in missing if m not in allow]
    verdict = "contaminated" if all_hits else "incomplete" if unallowed else "clean" if not missing else "clean-partial"
    body = dict(schema="datum-pod-scrub-1", tool=tool_pin(), index=dict(sha256=ix.head["index_sha256"], params=ix.head["params"],
                sources=ix.head["sources"]), coverage=dict(covered=sorted(k for k in ix.head["sources"] if k not in missing),
                missing=missing, allowed_missing=sorted(a for a in allow if a in missing)),
                datasets=datasets, hits=all_hits[:200], hit_items=len(all_hits), verdict=verdict)
    body = seal(body)
    write_json(receipt, body)
    print(f"verdict {verdict}; receipt {receipt} seal {body['seal']['body_sha256']}")
    return 1 if all_hits else 3 if unallowed else 0


# ---- the self-test: planted benchmark items ----
SYN = {"write": "create", "function": "routine", "return": "give back", "returns": "gives back", "given": "provided",
       "find": "determine", "check": "verify", "whether": "if", "list": "sequence", "lists": "sequences",
       "number": "value", "numbers": "values", "string": "text", "strings": "texts", "element": "item",
       "elements": "items", "array": "collection", "integer": "whole number", "integers": "whole numbers",
       "first": "initial", "last": "final", "largest": "biggest", "smallest": "tiniest", "maximum": "greatest",
       "minimum": "least", "count": "tally", "sum": "total", "remove": "delete", "contains": "includes",
       "each": "every", "input": "argument", "output": "result", "if": "when", "and": "plus", "of": "from",
       "in": "within", "to": "toward", "is": "happens to be", "are": "happen to be", "the": "that", "a": "one",
       "an": "one", "for": "regarding", "with": "using", "all": "every one of the", "should": "ought to",
       "you": "one", "be": "get", "that": "which", "two": "a pair of", "new": "fresh", "value": "amount",
       "values": "amounts", "between": "amid", "given.": "provided.", "only": "solely", "not": "never",
       "true": "True", "false": "False", "given,": "provided,", "list.": "sequence.", "string.": "text."}
POOL = ["alpha", "beta", "gamma", "delta", "omega", "kappa", "sigma", "theta", "zeta", "lam", "rho", "tau"]
NUM = re.compile(r"(?<![A-Za-z_0-9.])\d+(?![A-Za-z_0-9])")


def op_rename(item, rnd):
    trees = [t for t in (parse(v) for v in item.values()) if t is not None]
    names = sorted(set().union(*(bound(t) for t in trees)) if trees else set())
    real = {}
    for t in trees:
        for n in ast.walk(t):
            for a in ("name", "arg", "id"):
                v = getattr(n, a, None)
                if isinstance(v, str) and v.lower() in names: real.setdefault(v.lower(), set()).add(v)
    out = dict(item)
    for k, n in enumerate(names):
        new = f"{rnd.choice(POOL)}_{k}{rnd.randrange(10)}"
        for v in sorted(real.get(n, ())):
            out = {f: re.sub(rf"(?<![A-Za-z0-9_]){re.escape(v)}(?![A-Za-z0-9_])", new, s) for f, s in out.items()}
    return out


def op_format(item, rnd):
    out = {}
    for f, s in item.items():
        t = parse(s)
        if t is not None:
            try:
                u = ast.unparse(t)
            except Exception:
                u = s
            out[f] = "\n\n".join(re.sub(r"^((?:    )+)", lambda m: "  " * (len(m.group(1)) // 4), l, flags=re.M)
                                 for l in u.split("\n")).replace("'", '"')
        else:
            out[f] = textwrap.fill(" ".join(s.split()), 50)
    return out


def paraphrase(text):
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    def sub(words):
        return [SYN.get(w.lower(), w) for w in words]
    if len(sents) <= 1:
        w = text.split()
        h = (len(w) + 1) // 2
        return " ".join(sub(w[:h]) + w[h:])
    return "\n".join(" ".join(sub(s.split())) if i % 2 == 0 else s for i, s in enumerate(sents))


def op_paraphrase(item, rnd):
    out = {}
    for f, s in item.items():
        if parse(s) is None and f in ("spec",):
            out[f] = paraphrase(s)
            continue
        out[f] = re.sub(r'("""|\'\'\')(.*?)\1', lambda m: m.group(1) + paraphrase(m.group(2)) + m.group(1), s, flags=re.S)
    return out


def op_constants(item, rnd):
    return {f: NUM.sub(lambda m: m.group(0) if int(m.group(0)) < 2 else str(int(m.group(0)) + 3), s) for f, s in item.items()}


def names_of(n, ctx):
    return {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ctx)}


def op_reorder(item, rnd):
    """swap the first adjacent pair of one-line statements, imports or functions that share no written name"""
    out = dict(item)
    for f, s in item.items():
        t = parse(s)
        if t is None: continue
        lines = s.split("\n")
        for blk in [t] + [n for n in ast.walk(t) if isinstance(getattr(n, "body", None), list)]:
            body = blk.body
            for a, b in zip(body, body[1:]):
                simple = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Import, ast.ImportFrom)
                if isinstance(a, simple) and isinstance(b, simple) and a.lineno == a.end_lineno and b.lineno == b.end_lineno == a.lineno + 1:
                    wa, wb = names_of(a, ast.Store), names_of(b, ast.Store)
                    ra, rb = names_of(a, ast.Load), names_of(b, ast.Load)
                    if not (wa & (rb | wb)) and not (wb & ra):
                        lines[a.lineno - 1], lines[b.lineno - 1] = lines[b.lineno - 1], lines[a.lineno - 1]
                        out[f] = "\n".join(lines)
                        return out, True
                if isinstance(a, ast.FunctionDef) and isinstance(b, ast.FunctionDef) and blk is t:
                    seg_a = lines[a.lineno - 1 - len(a.decorator_list):a.end_lineno]
                    seg_b = lines[b.lineno - 1 - len(b.decorator_list):b.end_lineno]
                    lo, hi = a.lineno - 1 - len(a.decorator_list), b.end_lineno
                    mid = lines[a.end_lineno:b.lineno - 1 - len(b.decorator_list)]
                    lines[lo:hi] = seg_b + mid + seg_a
                    out[f] = "\n".join(lines)
                    return out, True
    return out, False


OPS = ("rename", "format", "paraphrase", "constants", "reorder")


def plant(item, op, rnd):
    if op == "rename": return op_rename(item, rnd), True
    if op == "format": return op_format(item, rnd), True
    if op == "paraphrase": return op_paraphrase(item, rnd), True
    if op == "constants": return op_constants(item, rnd), True
    if op == "reorder": return op_reorder(item, rnd)
    it, moved = op_reorder(op_paraphrase(op_constants(op_rename(item, rnd), rnd), rnd), rnd)
    return op_format(it, rnd), moved


def prompt_of(item):
    """the prompt alone, as a task's statement is shown: HumanEval and MBPP+ prompts, MBPP text and first test"""
    if "prompt" in item: return dict(prompt=item["prompt"])
    return dict(spec=item["spec"], tests=item["tests"].split("\n")[0])


def repo_functions():
    """every function of this repository's tools/*.py, as clean first-party items (the pod tools left out)"""
    out = []
    for fn in sorted(os.listdir(HERE)):
        if not fn.endswith(".py") or fn.startswith("pod_"): continue     # the pod tools hold the curricula themselves
        src = open(os.path.join(HERE, fn), encoding="utf-8").read()
        try:
            t = ast.parse(src)
        except SyntaxError:
            continue
        for n in ast.walk(t):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(dict(id=f"tools/{fn}:{n.name}:{n.lineno}", code=ast.get_source_segment(src, n) or ""))
    return out


def selftest(index_path, data, clean_files=(), seed=1, out=None):
    ix = Index(index_path)
    rnd = random.Random(seed)
    res = {}
    gate = True
    for src in ("humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "lcb"):
        if ix.head["sources"][src]["status"] != "indexed":
            res[src] = dict(status="not indexed: no planted items, not covered")
            if src == "lcb": gate = False
            continue
        base = benchmark_items(data, src)
        row = {}
        for op in OPS + ("all",):
            for shape in ("full", "prompt"):
                got = moved = n = 0
                misses = []
                for tid, item in base:
                    it = item if shape == "full" else prompt_of(item)
                    p, eff = plant(it, op, rnd)
                    n += 1; moved += eff
                    if [x for x in ix.screen(p) if x["source"] != "heldout"]: got += 1
                    else: misses.append(tid)
                gated = not (shape == "prompt" and op == "all")
                row[f"{op}/{shape}"] = dict(planted=n, caught=got, changed=moved, missed=misses[:20], gated=gated)
                if gated: gate &= got == n
        res[src] = row
        print(src, " ".join(f"{k}={v['caught']}/{v['planted']}" + ("" if v["gated"] else "(stress)") for k, v in row.items()))
    fp = {}
    sets = [(os.path.basename(p), load_jsonl(p)) for p in clean_files] + [("repo tools/*.py functions", repo_functions())]
    for name, rows in sets:
        flagged = [r.get("id") for r in rows if ix.screen(r)]
        fp[name] = dict(items=len(rows), flagged=len(flagged), rate=round(len(flagged) / max(1, len(rows)), 6), first=flagged[:10])
        print(f"clean {name}: {len(flagged)} of {len(rows)} flagged ({100 * len(flagged) / max(1, len(rows)):.2f} %)")
    body = dict(schema="datum-pod-scrub-selftest-1", tool=tool_pin(), index=ix.head["index_sha256"], seed=seed,
                planted=res, clean=fp, gate1=("PASS" if gate else "FAIL"),
                note=None if ix.head["sources"]["lcb"]["status"] == "indexed" else
                "LiveCodeBench not indexed: its plants are not run and gate 1 cannot pass for it")
    body = seal(body, "datum-pod-scrub-selftest")
    if out: write_json(out, body)
    hb = all(v["caught"] == v["planted"] for k, r in res.items() if "status" not in r for v in r.values() if v["gated"])
    print("gate 1:", body["gate1"], f"(gated HumanEval/MBPP plants: {'all caught' if hb else 'misses'}; LiveCodeBench: "
          + ("indexed" if ix.head["sources"]["lcb"]["status"] == "indexed" else "not indexed") + ")")
    return 0 if gate else 1


# ---- fetch ----
def fetch(data, lcb=False):
    import urllib.request
    os.makedirs(data, exist_ok=True)
    for name, (files, urls, pins) in SOURCES.items():
        if name == "lcb" and not lcb: continue
        for f, url, pin in zip(files, urls, pins):
            out = os.path.join(data, f)
            if not os.path.exists(out):
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "datum-pod-scrub"}), timeout=120) as r, \
                        open(out + ".part", "wb") as w:
                    for b in iter(lambda: r.read(1 << 20), b""): w.write(b)
                os.replace(out + ".part", out)
            got = sha_file(out)
            if pin and got != pin: sys.exit(f"refused: {f} is {got}, pinned {pin}")
            print(got, f)
    sys.path.insert(0, HERE)
    import gt_corpus
    n = 0
    for s in json.load(open(HELDOUT)):
        for f in s["files"]:
            gt_corpus.fetch(s["repo"], s["commit"], f["path"], f["sha256"], os.path.join(data, "heldout")); n += 1
    print(f"held-out: {n} files")
    n = 0
    for s in json.load(open(BACKGROUND)):
        for f in s["files"]:
            gt_corpus.fetch(s["repo"], s["commit"], f["path"], f["sha256"], os.path.join(data, "background")); n += 1
    print(f"background: {n} files")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("fetch"); a.add_argument("data"); a.add_argument("--lcb", action="store_true")
    a = sub.add_parser("index"); a.add_argument("data"); a.add_argument("out")
    a = sub.add_parser("scan"); a.add_argument("index"); a.add_argument("files", nargs="+")
    a.add_argument("--receipt", required=True); a.add_argument("--clean"); a.add_argument("--allow-missing", action="append", default=[])
    a = sub.add_parser("selftest"); a.add_argument("index"); a.add_argument("data"); a.add_argument("--clean", nargs="*", default=[])
    a.add_argument("--json"); a.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "fetch": return fetch(a.data, a.lcb)
    if a.cmd == "index": return build_index(a.data, a.out) and 0
    if a.cmd == "scan": return scan(a.index, a.files, a.receipt, a.clean, a.allow_missing)
    if a.cmd == "selftest": return selftest(a.index, a.data, a.clean, a.seed, a.json)


if __name__ == "__main__":
    sys.exit(main())
