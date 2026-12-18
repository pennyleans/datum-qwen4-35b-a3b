#!/usr/bin/env python3
"""Datum Pods python-edgecase curriculum (DP-3, spec section 4 tier 1 and 2): first-party function specs, boundary
bugs injected into a correct reference, and a sandboxed fuzz harness that keeps only verified trajectories.

  pod_pyfuzz.py gen OUT --index INDEX.npz [--seed S] [--jobs J] [--variants V]
      OUT/py-train.jsonl       spec, buggy candidate, failure witness -> minimal repair that passes every fuzz input
      OUT/dev-ratchet-256.jsonl  256 held-out tasks (synthesis and repair) of families disjoint from the train
                                families, each with its hidden tests (arguments and expected value)
      OUT/guard-128.jsonl      128 pinned prompts: prose, math, SQL, shell and baseline Python, each with a check
      OUT/py-gen.json          counts, families, the digest of every file, the sandbox used
      Items the contamination screen (pod_scrub.py, INDEX) hits are refused before the sets are cut.
  pod_pyfuzz.py selfcheck [--seed S]
      every family's reference against its independent oracle on its fuzz inputs (100 % required)
  pod_pyfuzz.py grade TASKS.jsonl ANSWERS.jsonl
      runs answers (id, output) against the tasks' tests in the sandbox; prints one JSON line a task

Every family has a reference (the repair), an oracle written another way, and an input generator weighted to the
boundaries: [], [0], one element, duplicates, negative and 64-bit-overflowing integers, duplicate keys, Unicode
(case folding, combining marks, non-ASCII digits, emoji), off-by-one slices, leap days. A mutant (range bound,
comparison boundary, slice bound, index shift, dropped guard, initial value, integer division, boolean operator,
membership, Unicode-narrowing, dropped abs or strip) is kept only when the fuzzer finds a failing input; the
smallest failing input is its witness, and the repair must pass every input. Candidates run in a subprocess:
fresh interpreter (-I -S), CPU, memory, file size and descriptor limits, 0.25 s of CPU per call (three
slow calls end a candidate), a temporary
working directory, PYTHONHASHSEED=0, and no network (a new network namespace when unshare allows it, and the
socket module disabled in every case). Seeds come from SHA-256 of names, so two runs give the same bytes."""
import argparse, ast, calendar, datetime, difflib, hashlib, json, math, os, random, re, shutil, string, subprocess
import sys, tempfile, unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import reduce

HERE = os.path.dirname(os.path.abspath(__file__))
N_TRAIN_INPUTS, N_DEV_TESTS = 160, 64

# ---- input generators: weighted to the boundaries ----
BIG = [2 ** 31 - 1, -2 ** 31, 2 ** 63 - 1, -2 ** 63, 2 ** 64 + 1, 10 ** 18, -10 ** 18, 10 ** 30]
TEXTS = ["", " ", "a", "A", "ab", "aA", "  x  ", "é", "É", "ß", "İ", "ﬁ", "naïve café", "ÀÉÎÕÜ", "😀", "a😀b",
         "e\u0301", "٣", "²", "Ⅻ", "\t\n", "a\u00a0b", "ΣΑΣ", "x_y-z", "123", "0", "-7", "Hello, World!",
         "  two  spaces ", "MiXeD cAsE", "Straße", "ǅungla", "ﬀ", "a,b,,c", "tab\tsep", "a" * 40, "ab ba"]
ALPHA = string.ascii_letters + "    ,.-_!?0123456789" + "éßİﬁ😀Ωж"


def ival(r, lo=-50, hi=50):
    c = r.random()
    if c < 0.15: return r.choice([0, 1, -1, 2, -2])
    if c < 0.25: return r.choice(BIG)
    return r.randint(lo, hi)


def small(r, lo=-9, hi=9):
    return r.choice([0, 1, -1, lo, hi]) if r.random() < 0.3 else r.randint(lo, hi)


def ilist(r, lo=-50, hi=50, n=9, big=True):
    c = r.random()
    if c < 0.08: return []
    if c < 0.14: return [0]
    if c < 0.2: return [ival(r) if big else r.randint(lo, hi)]
    k = r.randint(2, n)
    xs = [r.randint(lo, hi) for _ in range(k)]
    if r.random() < 0.3: xs += r.sample(xs, min(len(xs), 2))
    if r.random() < 0.2: xs.sort()
    if r.random() < 0.1: xs.sort(reverse=True)
    if big and r.random() < 0.1: xs = [ival(r) for _ in range(k)]
    if r.random() < 0.1: xs = [xs[0]] * k
    return xs


def text(r, alpha=ALPHA, n=14):
    if r.random() < 0.3: return r.choice(TEXTS)
    return "".join(r.choice(alpha) for _ in range(r.randint(1, n)))


def words(r):
    return [text(r, string.ascii_lowercase + "éß", 6) for _ in range(r.randint(0, 6))]


def intervals(r, n=6):
    out = []
    for _ in range(0 if r.random() < 0.1 else r.randint(1, n)):
        a = r.randint(-20, 20)
        out.append([a, a + r.choice([0, 0, 1, 2, 3, 5, 9])])
    if out and r.random() < 0.3: out.append(list(r.choice(out)))
    return out


def date(r):
    y = r.choice([1900, 2000, 2024, 2023, 2100, 1, 9999, 1996, 2001]) if r.random() < 0.4 else r.randint(1, 9999)
    m = r.choice([1, 2, 12]) if r.random() < 0.4 else r.randint(1, 12)
    d = calendar.monthrange(y, m)[1] if r.random() < 0.3 else r.choice([1, 28, 29]) if r.random() < 0.3 else r.randint(1, 28)
    return y, m, min(d, calendar.monthrange(y, m)[1])


def pairs(r, keys="abcde"):
    return [[r.choice(keys) if r.random() < 0.8 else text(r, "xyzé", 2), small(r)] for _ in range(0 if r.random() < 0.1 else r.randint(1, 8))]


# ---- families: names, parameters (canonical:alternate:alternate), description, reference, oracle, inputs ----
class Fam:
    def __init__(self, split, names, params, desc, ref, oracle, gen):
        self.split, self.names = split, names.split("|")
        self.params = [p.split(":") for p in params.split()]
        self.desc, self.ref, self.oracle, self.gen = desc, textwrap_dedent(ref), oracle, gen
        self.name = self.names[0]


def textwrap_dedent(s):
    import textwrap
    return ast.unparse(ast.parse(textwrap.dedent(s)))


def o_runmax(xs):
    return [max(xs[:i + 1]) for i in range(len(xs))]


def o_second(xs):
    d = sorted(set(xs))
    return d[-2] if len(d) >= 2 else None


def o_rotate(xs, k):
    if not xs: return []
    k %= len(xs)
    return xs[k:] + xs[:k]


def o_longest_run(xs):
    best = 0
    for i in range(len(xs)):
        j = i
        while j < len(xs) and xs[j] == xs[i]: j += 1
        best = max(best, j - i)
    return best


def o_merge(a, b):
    return sorted(a + b)


def o_base(n, b):
    if n == 0: return "0"
    digs, m = [], abs(n)
    while m: digs.append("0123456789abcdef"[m % b]); m //= b
    return ("-" if n < 0 else "") + "".join(reversed(digs))


def o_trim(xs):
    if len(xs) < 3: return []
    ys = list(xs)
    ys.remove(min(ys)); ys.remove(max(ys))
    return ys


def o_median_low(xs):
    return sorted(xs)[(len(xs) - 1) // 2] if xs else None


def o_mode(xs):
    if not xs: return None
    best = max(xs.count(v) for v in xs)
    return min(v for v in xs if xs.count(v) == best)


def o_rle(s):
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]: j += 1
        out.append(f"{s[i]}{j - i}")
        i = j
    return "".join(out)


def o_caesar(s, k):
    def sh(c):
        if "a" <= c <= "z": return chr((ord(c) - 97 + k) % 26 + 97)
        if "A" <= c <= "Z": return chr((ord(c) - 65 + k) % 26 + 65)
        return c
    return "".join(sh(c) for c in s)


def o_lcp(ws):
    if not ws: return ""
    p = os.path.commonprefix(ws)
    return p


def o_mask(s, keep):
    pos = [i for i, c in enumerate(s) if c in "0123456789"]
    hide = set(pos[:max(0, len(pos) - keep)])
    return "".join("*" if i in hide else c for i, c in enumerate(s))


def o_camel(s):
    return re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", s)


def o_invert(d):
    out = {}
    for k in sorted(d): out.setdefault(d[k], []).append(k)
    return out


def o_merge_counts(ps):
    out = {}
    for k, v in ps: out[k] = out.get(k, 0) + v
    return out


def o_first_index(xs):
    out = {}
    for i in range(len(xs) - 1, -1, -1): out[xs[i]] = i
    return dict(sorted(out.items(), key=lambda kv: kv[1]))


def o_group_len(ws):
    out = {}
    for w in ws: out.setdefault(len(w), []).append(w)
    return out


def o_parse_kv(s):
    out = {}
    for seg in s.split(";"):
        if "=" in seg:
            k, _, v = seg.partition("=")
            k, v = k.strip(), v.strip()
            if k and re.fullmatch(r"-?[0-9]+", v): out[k] = int(v)
    return out


def o_parse_ints(s):
    return [int(t) for t in re.split(r"\s*,\s*", s.strip()) if re.fullmatch(r"-?[0-9]+", t)] if s.strip() else []


def o_duration(s):
    tot = 0
    for num, unit in re.findall(r"([0-9]+)([hms])", s): tot += int(num) * {"h": 3600, "m": 60, "s": 1}[unit]
    return tot


def o_vercmp(a, b):
    x = [int(t) for t in a.split(".")]; y = [int(t) for t in b.split(".")]
    n = max(len(x), len(y)); x += [0] * (n - len(x)); y += [0] * (n - len(y))
    return (x > y) - (x < y)


def o_merge_iv(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return out


def o_covered(iv):
    pts = set()
    for a, b in iv: pts.update(range(a, b))
    return len(pts)


def o_gaps(iv, lo, hi):
    cov = set()
    for a, b in iv: cov.update(range(a, b))
    out, cur = [], None
    for x in range(lo, hi):
        if x not in cov:
            if cur is None: cur = [x, x + 1]
            else: cur[1] = x + 1
        elif cur is not None: out.append(cur); cur = None
    if cur is not None: out.append(cur)
    return out


def o_add_days(y, m, d, n):
    try:
        t = datetime.date(y, m, d) + datetime.timedelta(days=n)
        return [t.year, t.month, t.day]
    except OverflowError:
        return None


def o_weekday(y, m, d):
    return datetime.date(y, m, d).weekday()


def o_max_sub(xs):
    best = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs) + 1): best = max(best, sum(xs[i:j]))
    return best


def o_kth(xs, k):
    d = sorted(set(xs))
    return d[k - 1] if 1 <= k <= len(d) else None


def o_zigzag(a, b):
    out = []
    for i in range(max(len(a), len(b))):
        if i < len(a): out.append(a[i])
        if i < len(b): out.append(b[i])
    return out


def o_top(d):
    if not d: return None
    m = max(d.values())
    return min(k for k in d if d[k] == m)


def o_hhmm(s):
    m = re.fullmatch(r"([0-9]{2}):([0-9]{2})", s)
    if not m: return -1
    h, mi = int(m.group(1)), int(m.group(2))
    return h * 60 + mi if h < 24 and mi < 60 else -1


def o_overlap_pairs(iv):
    return sum(1 for i in range(len(iv)) for j in range(i + 1, len(iv)) if max(iv[i][0], iv[j][0]) < min(iv[i][1], iv[j][1]))


def o_days_between(a, b):
    return (datetime.date(*b) - datetime.date(*a)).days


def o_luhn(s):
    if not s or any(c not in "0123456789" for c in s): return False
    tot = 0
    for i, c in enumerate(reversed(s)):
        v = int(c) * (2 if i % 2 else 1)
        tot += v - 9 if v > 9 else v
    return tot % 10 == 0


def o_next_month(y, m):
    return [y + 1, 1] if m == 12 else [y, m + 1]


def o_squeeze(s):
    return " ".join(s.split(" ")).replace("  ", " ") if False else re.sub(r"(.)\1+", r"\1", s)


def o_balanced(s):
    st = []
    for c in s:
        if c in "([{": st.append(c)
        elif c in ")]}":
            if not st or "([{"[")]}".index(c)] != st.pop(): return False
    return not st


def o_column(n):
    out = ""
    while n:
        out = string.ascii_uppercase[(n - 1) % 26] + out
        n = (n - 1) // 26
    return out


def o_normpath(p):
    import posixpath
    q = posixpath.normpath("/" + p.lstrip("/"))
    return q


def o_clock(t, mins):
    h, m = map(int, t.split(":"))
    x = (h * 60 + m + mins) % (24 * 60)
    return f"{x // 60:02d}:{x % 60:02d}"


def o_bag_minus(a, b):
    from collections import Counter
    c = Counter(b)
    out = []
    for x in a:
        if c[x]: c[x] -= 1
        else: out.append(x)
    return out


T, D = "train", "dev"
FAMS = [
    Fam(T, "clamp_values|clip_all|bound_items", "xs:values:nums lo:low:floor hi:high:top",
        "Return a new list in which every integer of {xs} below {lo} becomes {lo} and every integer above {hi} becomes {hi}; the others are kept. {lo} <= {hi}.",
        """
        def f(xs, lo, hi):
            out = []
            for x in xs:
                if x < lo:
                    out.append(lo)
                elif x > hi:
                    out.append(hi)
                else:
                    out.append(x)
            return out""", lambda xs, lo, hi: [min(max(x, lo), hi) for x in xs],
        lambda r: (ilist(r), *sorted((small(r, -30, 30), small(r, -30, 30))))),
    Fam(T, "running_max|prefix_maxima|best_so_far", "xs:values:readings",
        "Return the list whose element i is the largest of the first i + 1 integers of {xs}. An empty list gives an empty list.",
        """
        def f(xs):
            out = []
            for i in range(len(xs)):
                if i == 0 or xs[i] > out[-1]:
                    out.append(xs[i])
                else:
                    out.append(out[-1])
            return out""", o_runmax, lambda r: (ilist(r),)),
    Fam(T, "second_largest|runner_up|next_best", "xs:values:scores",
        "Return the second largest distinct integer of {xs}, or None when {xs} holds fewer than two distinct values.",
        """
        def f(xs):
            if not xs:
                return None
            top = max(xs)
            rest = [x for x in xs if x < top]
            if not rest:
                return None
            return max(rest)""", o_second, lambda r: (ilist(r),)),
    Fam(T, "pairwise_diffs|step_sizes|deltas", "xs:values:series",
        "Return the list of differences between neighbors of {xs}: element i is {xs}[i + 1] - {xs}[i]. Lists shorter than two give [].",
        """
        def f(xs):
            out = []
            for i in range(len(xs) - 1):
                out.append(xs[i + 1] - xs[i])
            return out""", lambda xs: [b - a for a, b in zip(xs, xs[1:])], lambda r: (ilist(r),)),
    Fam(T, "count_between|tally_in_band|band_count", "xs:values:samples lo:low:start hi:high:stop",
        "Return how many integers of {xs} lie between {lo} and {hi}, both ends included. When {lo} > {hi} the answer is 0.",
        """
        def f(xs, lo, hi):
            n = 0
            for x in xs:
                if lo <= x <= hi:
                    n += 1
            return n""", lambda xs, lo, hi: sum(1 for x in xs if lo <= x <= hi),
        lambda r: (ilist(r, -10, 10), small(r), small(r))),
    Fam(T, "rotate_left|shift_ring|turn_list", "xs:values:ring k:steps:shift",
        "Return {xs} rotated left by {k} places: the first {k} elements move to the end. {k} may be negative or larger than the list; an empty list stays empty.",
        """
        def f(xs, k):
            if not xs:
                return []
            k = k % len(xs)
            return xs[k:] + xs[:k]""", o_rotate, lambda r: (ilist(r, big=False), ival(r, -12, 12))),
    Fam(T, "chunked|split_blocks|batches", "xs:values:items size:width:n",
        "Split {xs} into consecutive pieces of {size} elements (the last may be shorter) and return the list of pieces. {size} >= 1.",
        """
        def f(xs, size):
            out = []
            for i in range(0, len(xs), size):
                out.append(xs[i:i + size])
            return out""", lambda xs, size: [xs[i:i + size] for i in range(0, len(xs), size)],
        lambda r: (ilist(r, big=False), r.choice([1, 1, 2, 3, 4, 9]))),
    Fam(T, "window_sums|moving_sum|span_totals", "xs:values:series w:width:span",
        "Return the sums of every run of {w} consecutive integers of {xs}, in order. {w} >= 1; when {w} exceeds the length the result is [].",
        """
        def f(xs, w):
            out = []
            for i in range(len(xs) - w + 1):
                out.append(sum(xs[i:i + w]))
            return out""", lambda xs, w: [sum(xs[i:i + w]) for i in range(len(xs) - w + 1)],
        lambda r: (ilist(r), r.choice([1, 2, 3, 5, 9, 12]))),
    Fam(T, "longest_run|max_streak|longest_repeat", "xs:values:symbols",
        "Return the length of the longest block of equal neighboring values in {xs} (0 for an empty list).",
        """
        def f(xs):
            if not xs:
                return 0
            best = 1
            cur = 1
            for i in range(1, len(xs)):
                if xs[i] == xs[i - 1]:
                    cur += 1
                else:
                    cur = 1
                if cur > best:
                    best = cur
            return best""", o_longest_run, lambda r: (ilist(r, -2, 2),)),
    Fam(T, "unique_in_order|dedupe|first_seen", "xs:values:items",
        "Return the values of {xs} without repeats, each kept at its first position.",
        """
        def f(xs):
            seen = set()
            out = []
            for x in xs:
                if x not in seen:
                    seen.add(x)
                    out.append(x)
            return out""", lambda xs: list(dict.fromkeys(xs)), lambda r: (ilist(r, -4, 4),)),
    Fam(T, "merge_sorted|zip_sorted|join_ordered", "a:left:first b:right:second",
        "{a} and {b} are sorted ascending. Return one ascending list holding every element of both (duplicates kept).",
        """
        def f(a, b):
            i = 0
            j = 0
            out = []
            while i < len(a) and j < len(b):
                if a[i] <= b[j]:
                    out.append(a[i])
                    i += 1
                else:
                    out.append(b[j])
                    j += 1
            out.extend(a[i:])
            out.extend(b[j:])
            return out""", o_merge, lambda r: (sorted(ilist(r)), sorted(ilist(r)))),
    Fam(T, "last_index|rfind_value|final_position", "xs:values:items v:target:needle",
        "Return the index of the last element of {xs} equal to {v}, or -1 when there is none.",
        """
        def f(xs, v):
            for i in range(len(xs) - 1, -1, -1):
                if xs[i] == v:
                    return i
            return -1""", lambda xs, v: max([i for i, x in enumerate(xs) if x == v], default=-1),
        lambda r: (ilist(r, -3, 3), small(r, -3, 3))),
    Fam(T, "alternating_sum|signed_total|plus_minus", "xs:values:terms",
        "Return {xs}[0] - {xs}[1] + {xs}[2] - {xs}[3] + ... (0 for an empty list).",
        """
        def f(xs):
            total = 0
            for i in range(len(xs)):
                if i % 2 == 0:
                    total += xs[i]
                else:
                    total -= xs[i]
            return total""", lambda xs: sum(xs[0::2]) - sum(xs[1::2]), lambda r: (ilist(r),)),
    Fam(T, "digit_sum|sum_digits|digit_total", "n:value:number",
        "Return the sum of the decimal digits of the integer {n}; the sign is ignored.",
        """
        def f(n):
            n = abs(n)
            total = 0
            while n > 0:
                total += n % 10
                n //= 10
            return total""", lambda n: sum(int(c) for c in str(abs(n))), lambda r: (ival(r, -99999, 99999),)),
    Fam(T, "to_base|in_radix|render_base", "n:value:number b:base:radix",
        "Return the integer {n} written in base {b} (2 to 16) with lowercase digits 0-9a-f, a leading '-' for negatives, and '0' for zero.",
        """
        def f(n, b):
            if n == 0:
                return '0'
            digits = '0123456789abcdef'
            m = abs(n)
            out = ''
            while m > 0:
                out = digits[m % b] + out
                m //= b
            if n < 0:
                out = '-' + out
            return out""", o_base, lambda r: (ival(r, -5000, 5000), r.choice([2, 3, 8, 10, 16, 7]))),
    Fam(T, "gcd_all|common_divisor|shared_factor", "xs:values:numbers",
        "Return the greatest common divisor of all integers of {xs}, always >= 0; an empty list gives 0, and gcd(0, x) is |x|.",
        """
        def f(xs):
            g = 0
            for x in xs:
                a = abs(x)
                while a:
                    g, a = a, g % a
            return g""", lambda xs: reduce(math.gcd, xs, 0), lambda r: (ilist(r),)),
    Fam(T, "strictly_rising|is_increasing|climbs", "xs:values:series",
        "Return True when every integer of {xs} is larger than the one before it (lists of length 0 or 1 are rising), else False.",
        """
        def f(xs):
            for i in range(1, len(xs)):
                if xs[i] <= xs[i - 1]:
                    return False
            return True""", lambda xs: all(a < b for a, b in zip(xs, xs[1:])), lambda r: (ilist(r, -5, 5),)),
    Fam(T, "trim_extremes|drop_min_max|inner_values", "xs:values:scores",
        "Return {xs} without one occurrence of its smallest value and one of its largest (the first occurrences), keeping the order; lists of fewer than three elements give [].",
        """
        def f(xs):
            if len(xs) < 3:
                return []
            out = list(xs)
            out.remove(min(out))
            out.remove(max(out))
            return out""", o_trim, lambda r: (ilist(r, -4, 4),)),
    Fam(T, "median_low|lower_median|middle_value", "xs:values:samples",
        "Return the lower median of {xs}: the element at index (n - 1) // 2 of the sorted list, or None when {xs} is empty.",
        """
        def f(xs):
            if not xs:
                return None
            ys = sorted(xs)
            return ys[(len(ys) - 1) // 2]""", o_median_low, lambda r: (ilist(r),)),
    Fam(T, "most_common|mode_value|top_value", "xs:values:votes",
        "Return the value that occurs most often in {xs}, the smallest one on a tie, or None for an empty list.",
        """
        def f(xs):
            counts = {}
            for x in xs:
                counts[x] = counts.get(x, 0) + 1
            best = None
            for x in sorted(counts):
                if best is None or counts[x] > counts[best]:
                    best = x
            return best""", o_mode, lambda r: (ilist(r, -3, 3),)),
    Fam(T, "collapse_spaces|squash_blanks|tidy_spacing", "s:text:line",
        "Return {s} with every run of whitespace (as str.isspace sees it) replaced by one ASCII space and no whitespace at either end.",
        """
        def f(s):
            return ' '.join(s.split())""", lambda s: re.sub(r"\s+", " ", s).strip() if not any(c.isspace() and not re.match(r"\s", c) for c in s) else " ".join(s.split()),
        lambda r: (text(r, ALPHA + "\t\n\u00a0\u2003", 16),)),
    Fam(T, "count_vowels|vowel_tally|vowels_in", "s:text:word",
        "Return how many characters of {s} are one of the ASCII vowels a, e, i, o, u in either case; accented letters do not count.",
        """
        def f(s):
            n = 0
            for c in s:
                if c in 'aeiouAEIOU':
                    n += 1
            return n""", lambda s: sum(1 for c in s if c.lower() in "aeiou" and c.isascii()), lambda r: (text(r),)),
    Fam(T, "is_palindrome|reads_same|mirror_text", "s:text:phrase",
        "Return True when the string made of the str.casefold() forms of the characters of {s} for which str.isalnum() is true reads the same backwards.",
        """
        def f(s):
            keep = ''.join(c.casefold() for c in s if c.isalnum())
            return keep == keep[::-1]""", lambda s: (lambda t: all(t[i] == t[-1 - i] for i in range(len(t) // 2)))("".join(c.casefold() for c in s if c.isalnum())),
        lambda r: (r.choice(["", "a", "Aa", "ab", "A man, a plan", "Straße essartS", "ßSS", "İi", "x😀x", "Ab،bA"]) if r.random() < 0.4 else (lambda t: t + t[::-1][r.randint(0, 1):])(text(r, "abAB ,.éÉß", 6)),)),
    Fam(T, "run_length|rle_encode|pack_runs", "s:text:data",
        "Return the run-length code of {s}: each block of one repeated character becomes the character followed by the block length, e.g. 'aab' gives 'a2b1'.",
        """
        def f(s):
            out = []
            i = 0
            while i < len(s):
                j = i
                while j < len(s) and s[j] == s[i]:
                    j += 1
                out.append(s[i] + str(j - i))
                i = j
            return ''.join(out)""", o_rle, lambda r: (text(r, "aab😀é ", 10),)),
    Fam(T, "caesar|shift_letters|rotate_text", "s:text:message k:shift:key",
        "Shift every ASCII letter of {s} by {k} places in the alphabet, wrapping around and keeping its case; other characters stay. {k} may be any integer.",
        """
        def f(s, k):
            out = []
            for c in s:
                if 'a' <= c <= 'z':
                    out.append(chr((ord(c) - ord('a') + k) % 26 + ord('a')))
                elif 'A' <= c <= 'Z':
                    out.append(chr((ord(c) - ord('A') + k) % 26 + ord('A')))
                else:
                    out.append(c)
            return ''.join(out)""", o_caesar, lambda r: (text(r), ival(r, -60, 60))),
    Fam(T, "common_prefix|shared_start|lead_match", "ws:words:names",
        "Return the longest string that every string of {ws} starts with ('' for an empty list).",
        """
        def f(ws):
            if not ws:
                return ''
            p = ws[0]
            for w in ws[1:]:
                i = 0
                while i < len(p) and i < len(w) and p[i] == w[i]:
                    i += 1
                p = p[:i]
            return p""", o_lcp, lambda r: ([r.choice(["", "inter", "interval", "internal", "in", "é", "éa"]) + text(r, "ab", 3) for _ in range(r.randint(0, 4))],)),
    Fam(T, "word_lengths|token_sizes|lengths_of_words", "s:text:sentence",
        "Return the list of the lengths of the words of {s}, where words are the pieces str.split() returns.",
        """
        def f(s):
            return [len(w) for w in s.split()]""", lambda s: [len(w) for w in s.split()], lambda r: (text(r, ALPHA + "\t", 20),)),
    Fam(T, "mask_digits|hide_digits|redact_number", "s:text:card keep:visible:shown",
        "Replace every ASCII digit of {s} by '*' except the last {keep} digits; other characters stay. {keep} >= 0.",
        """
        def f(s, keep):
            total = sum(1 for c in s if c in '0123456789')
            seen = 0
            out = []
            for c in s:
                if c in '0123456789':
                    seen += 1
                    out.append('*' if seen <= total - keep else c)
                else:
                    out.append(c)
            return ''.join(out)""", o_mask, lambda r: (text(r, "0123456789-٣ ", 12), r.choice([0, 1, 2, 4, 20]))),
    Fam(T, "split_camel|camel_words|unjoin_camel", "s:name:ident",
        "Split the ASCII identifier {s} written in camelCase or PascalCase into its words: a word is an optional capital followed by lowercase letters or digits, or a run of capitals not followed by a lowercase letter.",
        """
        def f(s):
            import re
            return re.findall('[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])', s)""", o_camel,
        lambda r: ("".join(r.choice(["get", "Value", "HTTP", "Url", "x", "2", "ID", "A", "parse"]) for _ in range(r.randint(0, 4))),)),
    Fam(T, "invert_map|by_value|reverse_index", "d:table:mapping",
        "Return a dict from each value of the dict {d} to the sorted list of the keys that map to it.",
        """
        def f(d):
            out = {}
            for k in sorted(d):
                out.setdefault(d[k], []).append(k)
            return out""", o_invert, lambda r: ({text(r, "abcdé", 2): small(r, 0, 3) for _ in range(r.randint(0, 6))},)),
    Fam(T, "merge_counts|sum_pairs|tally_pairs", "ps:pairs:entries",
        "{ps} is a list of [key, count] pairs in which a key may repeat. Return a dict from each key to the sum of its counts, keys in order of first appearance.",
        """
        def f(ps):
            out = {}
            for k, v in ps:
                if k in out:
                    out[k] += v
                else:
                    out[k] = v
            return out""", o_merge_counts, lambda r: (pairs(r),)),
    Fam(T, "first_positions|first_index_map|earliest_at", "xs:values:items",
        "Return a dict from each value of {xs} to the index of its first occurrence, in order of first occurrence.",
        """
        def f(xs):
            out = {}
            for i, x in enumerate(xs):
                if x not in out:
                    out[x] = i
            return out""", o_first_index, lambda r: (ilist(r, -3, 3),)),
    Fam(T, "group_by_length|by_size|length_buckets", "ws:words:names",
        "Return a dict from each word length found in {ws} to the list of words of that length, in their original order.",
        """
        def f(ws):
            out = {}
            for w in ws:
                if len(w) not in out:
                    out[len(w)] = []
                out[len(w)].append(w)
            return out""", o_group_len, lambda r: (words(r),)),
    Fam(T, "changed_keys|dict_delta|key_changes", "a:old:before b:new:after",
        "Return the sorted list of keys that are in only one of the dicts {a} and {b}, or in both with different values.",
        """
        def f(a, b):
            out = []
            for k in set(a) | set(b):
                if k not in a or k not in b or a[k] != b[k]:
                    out.append(k)
            return sorted(out)""", lambda a, b: sorted(k for k in a.keys() | b.keys() if a.get(k, object()) != b.get(k, object())),
        lambda r: ({r.choice("abcdef"): small(r, 0, 2) for _ in range(r.randint(0, 5))}, {r.choice("abcdef"): small(r, 0, 2) for _ in range(r.randint(0, 5))})),
    Fam(T, "parse_settings|read_pairs|kv_parse", "s:text:line",
        "Parse {s} of the form 'key=value;key=value' into a dict of str to int. Keys and values are stripped of spaces; a segment without '=', with an empty key, or whose value is not an optional '-' and ASCII digits is skipped; a later key wins.",
        """
        def f(s):
            out = {}
            for seg in s.split(';'):
                if '=' not in seg:
                    continue
                k, v = seg.split('=', 1)
                k = k.strip()
                v = v.strip()
                body = v[1:] if v.startswith('-') else v
                if k and body and all(c in '0123456789' for c in body):
                    out[k] = int(v)
            return out""", o_parse_kv,
        lambda r: (";".join(r.choice(["a=1", "b = -2", "a=3", "=4", "c", "", "d=x", "e=٣", "f=-", " g =7 ", "h=1=2"]) for _ in range(r.randint(0, 5))),)),
    Fam(T, "parse_int_list|read_numbers|ints_from_csv", "s:text:csv",
        "Parse the comma-separated integers in {s} (spaces around commas allowed, each an optional '-' and ASCII digits) into a list, skipping pieces that are not such integers; a blank string gives [].",
        """
        def f(s):
            out = []
            if not s.strip():
                return out
            for part in s.split(','):
                t = part.strip()
                body = t[1:] if t.startswith('-') else t
                if body and all(c in '0123456789' for c in body):
                    out.append(int(t))
            return out""", o_parse_ints,
        lambda r: (", ".join(r.choice(["1", "-2", " 30 ", "", "x", "٣", "-", "007", "9999999999999999999"]) for _ in range(r.randint(0, 5))),)),
    Fam(T, "duration_seconds|parse_span|span_secs", "s:text:spec",
        "Return the number of seconds in a duration like '1h30m15s': each ASCII number followed by h, m or s adds hours, minutes or seconds; anything else is ignored.",
        """
        def f(s):
            total = 0
            num = ''
            for c in s:
                if c in '0123456789':
                    num += c
                else:
                    if num and c in 'hms':
                        total += int(num) * {'h': 3600, 'm': 60, 's': 1}[c]
                    num = ''
            return total""", o_duration,
        lambda r: ("".join(r.choice(["1h", "30m", "15s", "0s", "2", "x", "10h", "٣s", "m", "99999h"]) for _ in range(r.randint(0, 4))),)),
    Fam(T, "compare_versions|version_order|cmp_release", "a:left:mine b:right:theirs",
        "Compare the dotted version strings {a} and {b} (non-negative integers joined by '.'), numerically part by part with missing parts read as 0; return -1, 0 or 1.",
        """
        def f(a, b):
            x = [int(t) for t in a.split('.')]
            y = [int(t) for t in b.split('.')]
            n = max(len(x), len(y))
            x += [0] * (n - len(x))
            y += [0] * (n - len(y))
            for i in range(n):
                if x[i] != y[i]:
                    return -1 if x[i] < y[i] else 1
            return 0""", o_vercmp,
        lambda r: tuple(".".join(str(r.choice([0, 1, 2, 9, 10, 11, 100])) for _ in range(r.randint(1, 4))) for _ in range(2))),
    Fam(T, "merge_intervals|union_ranges|coalesce", "iv:ranges:spans",
        "{iv} is a list of [start, end] pairs with start <= end. Return the sorted list of merged pairs, where pairs that overlap or touch (end == next start) are joined.",
        """
        def f(iv):
            out = []
            for a, b in sorted(iv):
                if out and a <= out[-1][1]:
                    out[-1][1] = max(out[-1][1], b)
                else:
                    out.append([a, b])
            return out""", o_merge_iv, lambda r: (intervals(r),)),
    Fam(T, "covered_length|union_length|span_total", "iv:ranges:spans",
        "{iv} is a list of half-open integer ranges [start, end). Return how many integers lie in at least one of them.",
        """
        def f(iv):
            total = 0
            cur_a = cur_b = None
            for a, b in sorted(iv):
                if cur_b is None or a > cur_b:
                    if cur_b is not None:
                        total += cur_b - cur_a
                    cur_a, cur_b = a, b
                else:
                    cur_b = max(cur_b, b)
            if cur_b is not None:
                total += cur_b - cur_a
            return total""", o_covered, lambda r: (intervals(r),)),
    Fam(T, "find_gaps|uncovered|free_ranges", "iv:busy:taken lo:start:begin hi:stop:end",
        "{iv} holds half-open ranges [start, end). Return the sorted maximal half-open ranges inside [{lo}, {hi}) that no range of {iv} covers.",
        """
        def f(iv, lo, hi):
            out = []
            cur = lo
            for a, b in sorted(iv):
                if b <= cur or a >= b:
                    continue
                if a > cur:
                    out.append([cur, min(a, hi)])
                cur = max(cur, b)
                if cur >= hi:
                    break
            if cur < hi:
                out.append([cur, hi])
            return [g for g in out if g[0] < g[1]]""", o_gaps,
        lambda r: (intervals(r), *sorted((r.randint(-25, 10), r.randint(-10, 30))))),
    Fam(T, "is_leap|leap_year|has_feb29", "y:year:yr",
        "Return True when {y} is a leap year of the proleptic Gregorian calendar (divisible by 4, except centuries not divisible by 400).",
        """
        def f(y):
            return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)""", calendar.isleap,
        lambda r: (r.choice([1900, 2000, 2100, 2400, 1996, 2023, 0, 4, -4, 100, -100, -400]) if r.random() < 0.5 else r.randint(-3000, 3000),)),
    Fam(T, "month_days|days_in_month|month_length", "y:year:yr m:month:mon",
        "Return the number of days of month {m} (1 to 12) of year {y} in the Gregorian calendar.",
        """
        def f(y, m):
            if m == 2:
                return 29 if y % 4 == 0 and (y % 100 != 0 or y % 400 == 0) else 28
            if m in (4, 6, 9, 11):
                return 30
            return 31""", lambda y, m: calendar.monthrange(y, m)[1], lambda r: date(r)[:2]),
    Fam(T, "day_of_year|ordinal_day|yday", "y:year:yr m:month:mon d:day:dd",
        "Return the day number within its year (1 for January 1) of the valid Gregorian date {y}-{m}-{d}.",
        """
        def f(y, m, d):
            lengths = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
            if y % 4 == 0 and (y % 100 != 0 or y % 400 == 0):
                lengths[1] = 29
            return sum(lengths[:m - 1]) + d""", lambda y, m, d: datetime.date(y, m, d).timetuple().tm_yday, date),
    Fam(T, "add_days|shift_date|date_plus", "y:year:yr m:month:mon d:day:dd n:days:delta",
        "Return [year, month, day] of the Gregorian date {n} days after {y}-{m}-{d} ({n} may be negative), or None when the result leaves years 1 to 9999.",
        """
        def f(y, m, d, n):
            def leap(v):
                return v % 4 == 0 and (v % 100 != 0 or v % 400 == 0)
            def mlen(v, w):
                return [31, 29 if leap(v) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][w - 1]
            k = n
            while k > 0:
                if d < mlen(y, m):
                    d += 1
                elif m < 12:
                    m, d = m + 1, 1
                else:
                    y, m, d = y + 1, 1, 1
                k -= 1
            while k < 0:
                if d > 1:
                    d -= 1
                elif m > 1:
                    m = m - 1
                    d = mlen(y, m)
                else:
                    y, m, d = y - 1, 12, 31
                k += 1
            if y < 1 or y > 9999:
                return None
            return [y, m, d]""", o_add_days, lambda r: (*date(r), r.choice([0, 1, -1, 365, -366, 59, 60]) if r.random() < 0.5 else r.randint(-800, 800))),
    Fam(T, "weekday_index|day_of_week|weekday_of", "y:year:yr m:month:mon d:day:dd",
        "Return the weekday of the valid Gregorian date {y}-{m}-{d} as 0 for Monday through 6 for Sunday, computed without a clock.",
        """
        def f(y, m, d):
            t = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4]
            yy = y - 1 if m < 3 else y
            w = (yy + yy // 4 - yy // 100 + yy // 400 + t[m - 1] + d) % 7
            return (w + 6) % 7""", o_weekday, date),
    Fam(T, "squeeze_repeats|collapse_runs|dedupe_chars", "s:text:word",
        "Return {s} with every block of one repeated character reduced to a single copy ('aabccc' gives 'abc').",
        """
        def f(s):
            out = []
            for c in s:
                if not out or out[-1] != c:
                    out.append(c)
            return ''.join(out)""", o_squeeze, lambda r: (text(r, "aab  😀é", 10),)),
    Fam(T, "balanced_brackets|brackets_ok|well_nested", "s:text:expr",
        "Return True when the brackets (), [] and {{}} of {s} are balanced and properly nested; other characters are ignored.",
        """
        def f(s):
            pairs = {')': '(', ']': '[', '}': '{'}
            stack = []
            for c in s:
                if c in '([{':
                    stack.append(c)
                elif c in pairs:
                    if not stack or stack[-1] != pairs[c]:
                        return False
                    stack.pop()
            return not stack""", o_balanced, lambda r: (text(r, "()[]{}a", 10),)),
    # ---- dev families: disjoint from the train families, for Dev-Ratchet-256 only ----
    Fam(D, "count_distinct_abs|distinct_magnitudes|abs_kinds", "xs:values:nums",
        "Return how many different absolute values occur in {xs}.",
        """
        def f(xs):
            return len({abs(x) for x in xs})""", lambda xs: len(set(map(abs, xs))), lambda r: (ilist(r, -5, 5),)),
    Fam(D, "best_segment_sum|max_run_total|top_stretch", "xs:values:gains",
        "Return the largest sum of a contiguous non-empty part of {xs}, or 0 when that is negative or {xs} is empty.",
        """
        def f(xs):
            best = 0
            cur = 0
            for x in xs:
                cur = max(0, cur + x)
                best = max(best, cur)
            return best""", o_max_sub, lambda r: (ilist(r, -9, 9),)),
    Fam(D, "negatives_first|sign_partition|split_signs", "xs:values:nums",
        "Return {xs} reordered so that all negative integers come first, each group keeping its original order.",
        """
        def f(xs):
            return [x for x in xs if x < 0] + [x for x in xs if x >= 0]""", lambda xs: sorted(xs, key=lambda x: x >= 0), lambda r: (ilist(r, -5, 5),)),
    Fam(D, "kth_distinct|nth_smallest_unique|rank_value", "xs:values:nums k:rank:n",
        "Return the {k}-th smallest distinct value of {xs} (k = 1 is the smallest), or None when there is no such value.",
        """
        def f(xs, k):
            d = sorted(set(xs))
            if k < 1 or k > len(d):
                return None
            return d[k - 1]""", o_kth, lambda r: (ilist(r, -5, 5), small(r, -1, 6))),
    Fam(D, "interleave|weave_lists|alternate_merge", "a:left:first b:right:second",
        "Return the elements of {a} and {b} taken alternately, starting with {a}; when one list runs out the rest of the other follows.",
        """
        def f(a, b):
            out = []
            for i in range(max(len(a), len(b))):
                if i < len(a):
                    out.append(a[i])
                if i < len(b):
                    out.append(b[i])
            return out""", o_zigzag, lambda r: (ilist(r), ilist(r))),
    Fam(D, "letter_words|alpha_tokens|plain_words", "s:text:line",
        "Return the maximal runs of characters of {s} for which str.isalpha() is true, in order.",
        """
        def f(s):
            out = []
            cur = ''
            for c in s:
                if c.isalpha():
                    cur += c
                elif cur:
                    out.append(cur)
                    cur = ''
            if cur:
                out.append(cur)
            return out""", lambda s: re.findall(r"[^\W\d_]+", s) if all(c.isalpha() == bool(re.match(r"[^\W\d_]", c)) for c in s) else [w for w in "".join(c if c.isalpha() else " " for c in s).split(" ") if w],
        lambda r: (text(r),)),
    Fam(D, "case_counts|upper_lower|count_cases", "s:text:line",
        "Return [u, l]: how many characters of {s} are uppercase and how many lowercase, by str.isupper() and str.islower() on each character.",
        """
        def f(s):
            u = 0
            l = 0
            for c in s:
                if c.isupper():
                    u += 1
                elif c.islower():
                    l += 1
            return [u, l]""", lambda s: [sum(c.isupper() for c in s), sum(c.islower() for c in s)], lambda r: (text(r),)),
    Fam(D, "reverse_word_order|words_backward|flip_words", "s:text:sentence",
        "Return the words of {s} (the pieces str.split() returns) in reverse order, joined by single spaces.",
        """
        def f(s):
            return ' '.join(reversed(s.split()))""", lambda s: " ".join(s.split()[::-1]), lambda r: (text(r, ALPHA + "\t", 20),)),
    Fam(D, "hamming|char_mismatches|diff_count", "a:left:first b:right:second",
        "Return the number of positions where the strings {a} and {b} differ, or -1 when their lengths differ.",
        """
        def f(a, b):
            if len(a) != len(b):
                return -1
            return sum(1 for x, y in zip(a, b) if x != y)""", lambda a, b: -1 if len(a) != len(b) else sum(map(str.__ne__, a, b)),
        lambda r: (lambda a: (a, "".join(c if r.random() < 0.7 else r.choice("ab") for c in a) if r.random() < 0.7 else text(r, "ab", 4)))(text(r, "abé", 5))),
    Fam(D, "same_letters|is_anagram|letter_match", "a:left:first b:right:second",
        "Return True when {a} and {b} hold the same characters with the same counts after removing spaces and applying str.casefold().",
        """
        def f(a, b):
            x = sorted(a.replace(' ', '').casefold())
            y = sorted(b.replace(' ', '').casefold())
            return x == y""", lambda a, b: sorted("".join(a.casefold().split(" "))) == sorted("".join(b.casefold().split(" "))),
        lambda r: (lambda a: (a, "".join(r.sample(a, len(a))) if r.random() < 0.6 else text(r, "abß S", 5)))(text(r, "abßS ", 6))),
    Fam(D, "totals_by_key|pair_sums|grouped_total", "ps:pairs:rows",
        "{ps} is a list of [key, amount] pairs. Return a dict from key to the total amount, keys sorted.",
        """
        def f(ps):
            out = {}
            for k, v in ps:
                out[k] = out.get(k, 0) + v
            return dict(sorted(out.items()))""", lambda ps: dict(sorted(o_merge_counts(ps).items())), lambda r: (pairs(r),)),
    Fam(D, "top_key|leader|max_entry", "d:scores:table",
        "Return the key of the dict {d} with the largest value, the smallest such key on a tie, or None for an empty dict.",
        """
        def f(d):
            best = None
            for k in sorted(d):
                if best is None or d[k] > d[best]:
                    best = k
            return best""", o_top, lambda r: ({text(r, "abcé", 2): small(r) for _ in range(r.randint(0, 5))},)),
    Fam(D, "clock_minutes|hhmm_minutes|time_to_min", "s:text:stamp",
        "Return the minutes since midnight of a time 'HH:MM' (two ASCII digits each, hour below 24, minute below 60), or -1 for any other string.",
        """
        def f(s):
            if len(s) != 5 or s[2] != ':':
                return -1
            h, m = s[:2], s[3:]
            if not all(c in '0123456789' for c in h + m):
                return -1
            if int(h) > 23 or int(m) > 59:
                return -1
            return int(h) * 60 + int(m)""", o_hhmm,
        lambda r: (r.choice(["00:00", "23:59", "24:00", "12:60", "7:05", "07:5", "٠٧:٠٥", "ab:cd", "", "12:345"]) if r.random() < 0.4 else f"{r.randint(0, 30):02d}:{r.randint(0, 70):02d}",)),
    Fam(D, "count_overlaps|overlapping_pairs|clash_count", "iv:ranges:slots",
        "{iv} holds half-open ranges [start, end). Return how many pairs of them (i < j) share at least one integer.",
        """
        def f(iv):
            n = 0
            for i in range(len(iv)):
                for j in range(i + 1, len(iv)):
                    if max(iv[i][0], iv[j][0]) < min(iv[i][1], iv[j][1]):
                        n += 1
            return n""", o_overlap_pairs, lambda r: (intervals(r),)),
    Fam(D, "days_between|date_gap|day_distance", "a:start:first b:end:second",
        "{a} and {b} are valid Gregorian dates given as [year, month, day]. Return the number of days from {a} to {b} (negative when {b} is earlier).",
        """
        def f(a, b):
            def n(y, m, d):
                if m < 3:
                    y -= 1
                    m += 12
                return 365 * y + y // 4 - y // 100 + y // 400 + (153 * (m - 3) + 2) // 5 + d
            return n(*b) - n(*a)""", o_days_between, lambda r: (list(date(r)), list(date(r)))),
    Fam(D, "luhn_ok|card_checksum|luhn_valid", "s:digits:number",
        "Return True when {s} is a non-empty string of ASCII digits whose Luhn checksum is valid.",
        """
        def f(s):
            if not s or not all(c in '0123456789' for c in s):
                return False
            total = 0
            for i, c in enumerate(reversed(s)):
                v = int(c)
                if i % 2 == 1:
                    v *= 2
                    if v > 9:
                        v -= 9
                total += v
            return total % 10 == 0""", o_luhn,
        lambda r: (r.choice(["", "0", "79927398713", "79927398710", "4٣", "1 2"]) if r.random() < 0.3 else "".join(r.choice("0123456789") for _ in range(r.randint(1, 16))),)),
    Fam(D, "next_month|month_after|following_month", "y:year:yr m:month:mon",
        "Return [year, month] of the month after month {m} (1 to 12) of year {y}.",
        """
        def f(y, m):
            if m == 12:
                return [y + 1, 1]
            return [y, m + 1]""", o_next_month, lambda r: date(r)[:2]),
    Fam(D, "reverse_digits|mirror_number|flip_digits", "n:value:number",
        "Return the integer whose decimal digits are those of {n} in reverse order, keeping the sign of {n} (leading zeros vanish).",
        """
        def f(n):
            s = str(abs(n))[::-1]
            v = int(s)
            return -v if n < 0 else v""", lambda n: (-1 if n < 0 else 1) * int(str(abs(n))[::-1]), lambda r: (ival(r, -99999, 99999),)),
    Fam(D, "power_of_two|is_pow2|single_bit", "n:value:number",
        "Return True when the integer {n} is a power of two (1, 2, 4, ...); zero and negatives give False.",
        """
        def f(n):
            return n > 0 and n & n - 1 == 0""", lambda n: n > 0 and bin(n).count("1") == 1, lambda r: (r.choice([0, 1, 2, 3, 4, 6, 8, 2 ** 62, 2 ** 64, -2, -8, 2 ** 63 - 1]) if r.random() < 0.5 else ival(r),)),
    Fam(D, "column_title|sheet_column|col_letters", "n:index:number",
        "Return the spreadsheet column name of the 1-based column {n}: 1 is 'A', 26 is 'Z', 27 is 'AA', 28 is 'AB'. {n} >= 1.",
        """
        def f(n):
            out = ''
            while n > 0:
                n, r = divmod(n - 1, 26)
                out = chr(ord('A') + r) + out
            return out""", lambda n: o_column(n), lambda r: (r.choice([1, 26, 27, 52, 53, 702, 703, 18278, 18279]) if r.random() < 0.4 else r.randint(1, 20000),)),
    Fam(D, "invoice_cents|bill_total|order_sum", "lines:items:rows pct:discount:off",
        "{lines} is a list of [quantity, unit price in cents]. Return the total in cents after a {pct} percent discount (0 to 100), where the discount in cents is rounded down.",
        """
        def f(lines, pct):
            total = 0
            for q, c in lines:
                total += q * c
            return total - total * pct // 100""", lambda lines, pct: (lambda t: t - (t * pct) // 100)(sum(q * c for q, c in lines)),
        lambda r: ([[r.randint(0, 9), r.choice([0, 1, 99, 250, 1999, 10 ** 12])] for _ in range(r.randint(0, 5))], r.choice([0, 1, 10, 33, 50, 99, 100]))),
    Fam(D, "normalize_path|clean_path|canonical_path", "p:path:route",
        "{p} is an absolute POSIX path (it starts with '/'). Return it with repeated slashes merged, '.' parts removed and each '..' removing the part before it ('..' at the root stays at the root); the result starts with '/' and has no trailing slash except for the root.",
        """
        def f(p):
            parts = []
            for seg in p.split('/'):
                if seg == '' or seg == '.':
                    continue
                if seg == '..':
                    if parts:
                        parts.pop()
                else:
                    parts.append(seg)
            return '/' + '/'.join(parts)""", lambda p: o_normpath(p),
        lambda r: ("/" + "/".join(r.choice(["a", "b", "..", ".", "", "c.d", "...", "é"]) for _ in range(r.randint(0, 6))),)),
    Fam(D, "pack_flags|bits_to_int|flags_value", "bits:flags:switches",
        "Return the integer whose bit i is set exactly when {bits}[i] is True (bit 0 is the least significant).",
        """
        def f(bits):
            n = 0
            for i in range(len(bits)):
                if bits[i]:
                    n |= 1 << i
            return n""", lambda bits: sum(1 << i for i, b in enumerate(bits) if b), lambda r: ([r.random() < 0.5 for _ in range(r.choice([0, 1, 8, 63, 64, 65, r.randint(0, 20)]))],)),
    Fam(D, "unpack_flags|int_to_bits|flag_list", "n:value:mask width:count_bits:size",
        "Return the list of {width} booleans whose element i is True exactly when bit i of the non-negative integer {n} is set.",
        """
        def f(n, width):
            return [n >> i & 1 == 1 for i in range(width)]""", lambda n, width: [bool(n & (1 << i)) for i in range(width)],
        lambda r: (abs(ival(r, 0, 300)), r.choice([0, 1, 8, 9, 64, 65]))),
    Fam(D, "clock_add|time_plus|shift_clock", "t:time:stamp mins:minutes:delta",
        "{t} is a time 'HH:MM' (00:00 to 23:59). Return the time {mins} minutes later as 'HH:MM', wrapping around midnight; {mins} may be negative or span many days.",
        """
        def f(t, mins):
            total = int(t[:2]) * 60 + int(t[3:]) + mins
            total %= 1440
            return '%02d:%02d' % (total // 60, total % 60)""", lambda t, mins: o_clock(t, mins),
        lambda r: (f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}" if r.random() < 0.7 else r.choice(["00:00", "23:59", "12:00"]), ival(r, -3000, 3000))),
    Fam(D, "word_hits|count_word|occurrences", "s:text:doc w:word:term",
        "Return how many words of {s} equal {w} after str.casefold(), where the words of {s} are its maximal runs of characters for which str.isalpha() is true.",
        """
        def f(s, w):
            target = w.casefold()
            n = 0
            cur = ''
            for c in s + ' ':
                if c.isalpha():
                    cur += c
                else:
                    if cur and cur.casefold() == target:
                        n += 1
                    cur = ''
            return n""", lambda s, w: sum(1 for x in "".join(c if c.isalpha() else " " for c in s).split(" ") if x and x.casefold() == w.casefold()),
        lambda r: (" ".join(r.choice(["cat", "Cat", "CAT", "cats", "dog", "straße", "STRASSE", "x1", "cat,cat"]) for _ in range(r.randint(0, 6))), r.choice(["cat", "Straße", "dog", "", "x"]))),
    Fam(D, "window_max|sliding_peak|span_maxima", "xs:values:series w:width:span",
        "Return the largest value of every run of {w} consecutive integers of {xs}, in order; {w} >= 1, and [] when {w} exceeds the length.",
        """
        def f(xs, w):
            out = []
            for i in range(len(xs) - w + 1):
                out.append(max(xs[i:i + w]))
            return out""", lambda xs, w: [max(xs[i:i + w]) for i in range(len(xs) - w + 1)], lambda r: (ilist(r), r.choice([1, 2, 3, 5, 9, 12]))),
    Fam(D, "histogram_bins|bin_counts|bucket_counts", "xs:values:samples edges:bounds:cuts",
        "{edges} is a strictly increasing list. Return the list whose element i counts the values v of {xs} with {edges}[i] <= v < {edges}[i + 1]; other values are not counted.",
        """
        def f(xs, edges):
            out = [0] * max(0, len(edges) - 1)
            for v in xs:
                for i in range(len(edges) - 1):
                    if edges[i] <= v < edges[i + 1]:
                        out[i] += 1
                        break
            return out""", lambda xs, edges: [sum(1 for v in xs if a <= v < b) for a, b in zip(edges, edges[1:])],
        lambda r: (ilist(r, -20, 20), sorted(set(r.randint(-25, 25) for _ in range(r.randint(0, 5)))))),
    Fam(D, "hex_color|rgb_code|color_hex", "r:red:rr g:green:gg b:blue:bb",
        "Return the color '#rrggbb' in lowercase hexadecimal, after clamping each of {r}, {g} and {b} to 0..255.",
        """
        def f(r, g, b):
            out = '#'
            for v in (r, g, b):
                v = min(255, max(0, v))
                out += '%02x' % v
            return out""", lambda r, g, b: "#" + "".join(format(min(max(v, 0), 255), "02x") for v in (r, g, b)),
        lambda r: tuple(r.choice([0, 255, 256, -1, 16, 15, 10 ** 9]) if r.random() < 0.4 else r.randint(0, 255) for _ in range(3))),
    Fam(D, "fair_split|even_parts|share_out", "n:total:amount k:parts:ways",
        "Split the non-negative integer {n} into {k} >= 1 parts that differ by at most one, larger parts first, and return the list of parts.",
        """
        def f(n, k):
            base = n // k
            extra = n % k
            out = []
            for i in range(k):
                out.append(base + 1 if i < extra else base)
            return out""", lambda n, k: [n // k + (1 if i < n % k else 0) for i in range(k)], lambda r: (abs(ival(r, 0, 100)) % 10 ** 6, r.choice([1, 2, 3, 7, 10]))),
    Fam(D, "multiset_minus|remove_each|subtract_bag", "a:items:pool b:taken:used",
        "Return {a} with one occurrence removed for each element of {b} (as many times as it occurs in {b}), keeping the order of what is left; elements of {b} missing from {a} are ignored.",
        """
        def f(a, b):
            need = {}
            for x in b:
                need[x] = need.get(x, 0) + 1
            out = []
            for x in a:
                if need.get(x, 0) > 0:
                    need[x] -= 1
                else:
                    out.append(x)
            return out""", lambda a, b: o_bag_minus(a, b), lambda r: (ilist(r, -3, 3), ilist(r, -3, 3))),
    Fam(D, "dense_ranks|rank_values|order_ranks", "xs:values:scores",
        "Return the dense rank of each element of {xs}: 1 for the smallest value, equal values get equal ranks, and ranks have no gaps.",
        """
        def f(xs):
            order = sorted(set(xs))
            rank = {v: i + 1 for i, v in enumerate(order)}
            return [rank[x] for x in xs]""", lambda xs: [len({y for y in xs if y < x}) + 1 for x in xs], lambda r: (ilist(r, -4, 4),)),
    Fam(D, "nearest_multiple|round_to_step|snap_value", "n:value:x k:step:unit",
        "Return the multiple of {k} (k >= 1) nearest to {n}; on a tie return the larger one.",
        """
        def f(n, k):
            low = n // k * k
            if n - low * 1 >= low + k - n:
                return low + k
            return low""", lambda n, k: min((n // k * k, n // k * k + k), key=lambda m: (abs(n - m), -m)),
        lambda r: (ival(r, -100, 100), r.choice([1, 2, 3, 5, 10, 7]))),
]


# ---- the sandbox ----
RUNNER = r'''
import ast, json, signal, sys, resource
try:
    import socket
    def _no(*a, **k): raise OSError("network disabled in the sandbox")
    socket.socket = _no; socket.create_connection = _no; socket.getaddrinfo = _no
except Exception: pass
resource.setrlimit(resource.RLIMIT_CPU, (30, 31))
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
def _alarm(*a): raise TimeoutError("call used over 0.25 s of CPU")
signal.signal(signal.SIGPROF, _alarm)
jobs = json.loads(sys.stdin.read())
out = []
for job in jobs:
    res = []
    ns = {"__name__": "candidate"}
    try:
        exec(compile(job["code"], "<candidate>", "exec"), ns)
        fn = ns[job["fn"]]
    except BaseException as e:
        out.append({"load": type(e).__name__}); continue
    slow = 0
    for a in job["inputs"]:
        if slow >= 3:
            res.append({"e": "TimeoutError"}); continue
        args = ast.literal_eval(a)
        try:
            signal.setitimer(signal.ITIMER_PROF, 0.25)
            v = fn(*args)
            signal.setitimer(signal.ITIMER_PROF, 0)
            r = repr(v)
            ast.literal_eval(r)
            res.append({"r": r})
        except BaseException as e:
            signal.setitimer(signal.ITIMER_PROF, 0)
            slow += isinstance(e, TimeoutError)
            res.append({"e": type(e).__name__})
    out.append({"res": res})
sys.stdout.write(json.dumps(out))
'''
_unshare = None


def net_isolation():
    global _unshare
    if _unshare is None:
        u = shutil.which("unshare")
        _unshare = bool(u) and subprocess.run([u, "-rn", "true"], capture_output=True).returncode == 0
    return "network namespace (unshare -rn) and socket disabled" if _unshare else "socket disabled (no unshare)"


def sandbox(jobs, timeout=120):
    """[(code, fn, [args repr])] -> [{"load": exc} | {"res": [{"r": repr} | {"e": exc}]}]"""
    net_isolation()
    d = tempfile.mkdtemp(prefix="podfuzz-")
    try:
        cmd = [sys.executable, "-I", "-S", "-c", RUNNER]
        if _unshare: cmd = ["unshare", "-rn"] + cmd
        p = subprocess.run(cmd, input=json.dumps([dict(code=c, fn=f, inputs=i) for c, f, i in jobs]), capture_output=True,
                           text=True, cwd=d, timeout=timeout, env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"})
        if p.returncode != 0:
            if len(jobs) > 1: return [x for j in jobs for x in sandbox([j], timeout)]     # one bad job spoils no other
            return [{"load": f"sandbox exit {p.returncode}"}]
        return json.loads(p.stdout)
    except subprocess.TimeoutExpired:
        if len(jobs) > 1: return [x for j in jobs for x in sandbox([j], timeout)]
        return [{"load": "sandbox timeout"}]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def same(a, b):
    """equality that tells True from 1 and a list from a tuple"""
    if type(a) is not type(b): return False
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


# ---- mutants ----
def mutants(src):
    """[(op, source)] of every single-site boundary mutation of the reference that still compiles"""
    base = ast.parse(src)
    sites = []
    for n in ast.walk(base):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "range" and n.args:
            for k in range(len(n.args)):
                for dlt in (-1, 1): sites.append(("range_bound", n, ("arg", k, dlt)))
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in (ast.Lt, ast.LtE, ast.Gt, ast.GtE):
            sites.append(("cmp_boundary", n, ("cmp",)))
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in (ast.In, ast.NotIn):
            sites.append(("membership", n, ("mem",)))
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice):
            for part in ("lower", "upper"):
                for dlt in (-1, 1): sites.append(("slice_bound", n, ("slice", part, dlt)))
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, (ast.Name, ast.BinOp)):
            for dlt in (-1, 1): sites.append(("index_shift", n, ("index", dlt)))
        elif isinstance(n, ast.If) and not n.orelse and n.body and isinstance(n.body[-1], (ast.Return, ast.Continue, ast.Break)):
            sites.append(("drop_guard", n, ("drop",)))
        elif isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant) and type(n.value.value) is int:
            sites.append(("init_value", n, ("init",)))
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.FloorDiv):
            sites.append(("int_division", n, ("div",)))
        elif isinstance(n, ast.BoolOp):
            sites.append(("bool_op", n, ("bool",)))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("casefold", "isalpha", "isalnum", "isdigit", "isspace", "strip", "split", "lower"):
            sites.append(("unicode_narrow", n, ("uni",)))
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "abs":
            sites.append(("drop_abs", n, ("abs",)))
    out, seen = [], {ast.unparse(base)}
    for idx in range(len(sites)):
        t = ast.parse(src)
        tn = [x for x in ast.walk(t)]
        bn = [x for x in ast.walk(base)]
        op, node, how = sites[idx]
        m = tn[bn.index(node)]
        ok = apply(t, m, how)
        if not ok: continue
        try:
            s = ast.unparse(ast.fix_missing_locations(t))
            compile(s, "<m>", "exec")
        except Exception:
            continue
        if s not in seen:
            seen.add(s); out.append((op, s))
    return out


def plus(e, d):
    if isinstance(e, ast.BinOp) and isinstance(e.right, ast.Constant) and type(e.right.value) is int and isinstance(e.op, (ast.Add, ast.Sub)):
        v = e.right.value * (1 if isinstance(e.op, ast.Add) else -1) + d
        if v == 0: return e.left
        return ast.BinOp(e.left, ast.Add() if v > 0 else ast.Sub(), ast.Constant(abs(v)))
    return ast.BinOp(e, ast.Add() if d > 0 else ast.Sub(), ast.Constant(abs(d)))


def apply(tree, m, how):
    k = how[0]
    if k == "arg":
        m.args[how[1]] = plus(m.args[how[1]], how[2]); return True
    if k == "cmp":
        m.ops[0] = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}[type(m.ops[0])](); return True
    if k == "mem":
        m.ops[0] = ast.NotIn() if isinstance(m.ops[0], ast.In) else ast.In(); return True
    if k == "slice":
        cur = getattr(m.slice, how[1])
        if cur is None:
            if how[1] == "lower" and how[2] > 0: setattr(m.slice, "lower", ast.Constant(1)); return True
            return False
        setattr(m.slice, how[1], plus(cur, how[2])); return True
    if k == "index":
        m.slice = plus(m.slice, how[1]); return True
    if k == "drop":
        for p in ast.walk(tree):
            for f in ("body", "orelse"):
                b = getattr(p, f, None)
                if isinstance(b, list) and m in b:
                    b.remove(m)
                    if not b: b.append(ast.Pass())
                    return True
        return False
    if k == "init":
        m.value = ast.Constant(1 if m.value.value == 0 else 0); return True
    if k == "div":
        new = ast.Call(ast.Name("int", ast.Load()), [ast.BinOp(m.left, ast.Div(), m.right)], [])
        for p in ast.walk(tree):
            for f, v in ast.iter_fields(p):
                if v is m: setattr(p, f, new); return True
                if isinstance(v, list) and m in v: v[v.index(m)] = new; return True
        return False
    if k == "bool":
        m.op = ast.Or() if isinstance(m.op, ast.And) else ast.And(); return True
    if k == "uni":
        a = m.func.attr
        new = {"casefold": "lower", "isalpha": "isascii", "isalnum": "isidentifier", "isdigit": "isdecimal", "isspace": "isprintable",
               "lower": "upper"}.get(a)
        if a in ("strip", "split"):
            if a == "strip": new = "lstrip"
            elif m.args: return False
            else: m.args = [ast.Constant(" ")]; return True
        m.func.attr = new; return True
    if k == "abs":
        for p in ast.walk(tree):
            for f, v in ast.iter_fields(p):
                if v is m: setattr(p, f, m.args[0]); return True
                if isinstance(v, list) and m in v: v[v.index(m)] = m.args[0]; return True
        return False
    return False


# ---- trajectories ----
def seed_of(*parts):
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()[:8], "little")


def variant(fam, k):
    """(function name, {canonical param: name}, spec text, code renamer) of surface variant k"""
    fn = fam.names[k % len(fam.names)]
    pm = {p[0]: p[(k // len(fam.names) + k) % len(p)] for p in fam.params}
    if len(set(pm.values())) < len(pm): pm = {p[0]: p[0] for p in fam.params}
    lead = ["Write a Python function `{sig}`. {desc}", "Implement `{sig}`: {desc}", "{desc}\nSignature: `{sig}`",
            "Task: {desc} Name the function `{sig}`."][k % 4]
    sig = f"{fn}({', '.join(pm[p[0]] for p in fam.params)})"
    desc = fam.desc.format(**pm)
    return fn, pm, lead.format(sig=sig, desc=desc), sig


def rename(src, fn, pm):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, ast.FunctionDef) and n.name == "f": n.name = fn
        elif isinstance(n, ast.arg) and n.arg in pm: n.arg = pm[n.arg]
        elif isinstance(n, ast.Name) and n.id in pm: n.id = pm[n.id]
    return ast.unparse(t)


def inputs_for(fam, seed, n):
    r = random.Random(seed)
    seen, out = set(), []
    for _ in range(n * 4):
        a = fam.gen(r)
        s = repr(tuple(a))
        if s not in seen:
            seen.add(s); out.append(s)
        if len(out) == n: break
    return out


def expected(fam, inputs):
    out = []
    for s in inputs:
        try:
            out.append(("r", fam.oracle(*ast.literal_eval(s))))
        except Exception as e:
            out.append(("e", type(e).__name__))
    return out


def judge(res, exp):
    """indices of failing inputs"""
    if "load" in res: return list(range(len(exp)))
    bad = []
    for i, (got, (kind, want)) in enumerate(zip(res["res"], exp)):
        if kind == "e" or "e" in got or not same(ast.literal_eval(got["r"]), want): bad.append(i)
    return bad


def witness(inputs, bad, res, exp):
    i = min(bad, key=lambda j: (len(inputs[j]), inputs[j]))
    got = res["res"][i] if "res" in res else {"e": res["load"]}
    return dict(args=inputs[i], expected=repr(exp[i][1]), got=got.get("r") or ("raises " + got["e"]))


def diff(a, b):
    return [l for l in difflib.unified_diff(a.split("\n"), b.split("\n"), "candidate", "repair", n=1, lineterm="")][2:]


def selfcheck(seed, jobs=4):
    bad = []
    def one(fam):
        ins = inputs_for(fam, seed_of(seed, fam.name, "check"), N_TRAIN_INPUTS)
        exp = expected(fam, ins)
        [res] = sandbox([(rename(fam.ref, fam.names[0], {}), fam.names[0], ins)])
        b = judge(res, exp)
        return fam.name, len(ins), b, (witness(ins, b, res, exp) if b else None)
    with ThreadPoolExecutor(jobs) as ex:
        for name, n, b, w in ex.map(one, FAMS):
            if b: bad.append(name)
            print(f"{'ok ' if not b else 'BAD'} {name}: {n - len(b)}/{n}" + (f" first failure {w}" if w else ""))
    return bad


def family_trajectories(fam, seed, variants):
    """train: [trajectory] for every mutant the fuzzer catches, in each surface variant"""
    muts = mutants(fam.ref)
    jobs, meta = [], []
    for k in range(variants):
        fn, pm, spec, sig = variant(fam, k)
        ins = inputs_for(fam, seed_of(seed, fam.name, k), N_TRAIN_INPUTS)
        repair = rename(fam.ref, fn, pm)
        jobs.append((repair, fn, ins)); meta.append(("repair", k, None, fn, pm, spec, sig, ins, repair))
        for mi, (op, m) in enumerate(muts):
            cand = rename(m, fn, pm)
            jobs.append((cand, fn, ins)); meta.append(("cand", k, (mi, op), fn, pm, spec, sig, ins, cand))
    res = []
    for i in range(0, len(jobs), 40): res += sandbox(jobs[i:i + 40])
    out, repair_ok = [], {}
    exp_cache = {}
    for (kind, k, mo, fn, pm, spec, sig, ins, code), r in zip(meta, res):
        exp = exp_cache.setdefault(k, expected(fam, ins))
        bad = judge(r, exp)
        if kind == "repair":
            repair_ok[k] = (not bad, code); continue
        if not repair_ok[k][0] or not bad: continue
        mi, op = mo
        out.append(dict(id=f"py/{fam.split}/{fam.name}/{mi:02d}.{k}", split=fam.split, lang="python", family=fam.name,
                        kind="repair", op=op, spec=spec, signature=f"def {sig}", candidate=code,
                        witness=witness(ins, bad, r, exp), repair=repair_ok[k][1], diff=diff(code, repair_ok[k][1]),
                        fuzz=dict(inputs=len(ins), inputs_sha256=hashlib.sha256("\n".join(ins).encode()).hexdigest(),
                                  repair_pass=len(ins), candidate_fail=len(bad))))
    return out, [k for k, (ok, _) in repair_ok.items() if not ok]


def dev_tasks(fam, seed):
    """dev: synthesis tasks (6 variants) and repair tasks (each caught mutant, 3 variants), with hidden tests"""
    out = []
    trajs, broken = family_trajectories(fam, seed, 3)
    for k in range(6):
        fn, pm, spec, sig = variant(fam, k)
        ins = inputs_for(fam, seed_of(seed, fam.name, "dev", k), N_DEV_TESTS)
        exp = expected(fam, ins)
        ref = rename(fam.ref, fn, pm)
        [r] = sandbox([(ref, fn, ins)])
        if judge(r, exp): broken.append(k); continue
        out.append(dict(id=f"py/dev/{fam.name}/synth.{k}", split="dev", lang="python", family=fam.name, kind="synth",
                        prompt=spec, signature=f"def {sig}", fn=fn,
                        tests=[dict(args=a, expect=repr(e[1])) for a, e in zip(ins, exp)], reference=ref))
    for t in trajs:
        ins = inputs_for(fam, seed_of(seed, fam.name, "devrep", t["id"]), N_DEV_TESTS)
        exp = expected(fam, ins)
        fn = t["signature"][4:].split("(")[0]
        [r] = sandbox([(t["candidate"], fn, ins)])
        if not judge(r, exp): continue      # the hidden tests must also catch the bug
        prompt = (f"{t['spec']}\n\nThis candidate fails: called with arguments {t['witness']['args']} it gives "
                  f"{t['witness']['got']}, expected {t['witness']['expected']}.\n\n{t['candidate']}\n\nGive the corrected function.")
        head, last = t["id"].rsplit("/", 1)
        out.append(dict(id=f"{head}/rep{last}", split="dev", lang="python", family=fam.name, kind="repair", op=t["op"], prompt=prompt,
                        signature=t["signature"], fn=fn, candidate=t["candidate"], witness=t["witness"],
                        tests=[dict(args=a, expect=repr(e[1])) for a, e in zip(ins, exp)], reference=t["repair"]))
    return out, broken


# ---- Guard-128: pinned multi-domain prompts ----
def guard_prompts(seed):
    r = random.Random(seed_of(seed, "guard"))
    out = []
    prose = [("a lighthouse keeper's first winter", "lighthouse"), ("why bread rises", "yeast"), ("a rainy market morning", "rain"),
             ("the history of the bicycle", "bicycle"), ("how tides work", "moon"), ("a letter thanking a neighbor", "thank"),
             ("caring for a cast-iron pan", "oil"), ("a fox crossing a frozen river", "fox"), ("what a compass does", "north"),
             ("planting tomatoes in spring", "tomato"), ("a short apology for a late reply", "sorry"), ("the life of a honeybee", "hive"),
             ("a train leaving at dawn", "train"), ("how to fold a paper crane", "fold"), ("an owl at midnight", "owl"),
             ("choosing running shoes", "shoe"), ("a recipe card for lentil soup", "lentil"), ("the sound of a violin", "string"),
             ("packing for a camping trip", "tent"), ("a museum guard's quiet day", "museum"), ("why leaves change color", "leaf"),
             ("a kite on a windy beach", "kite"), ("learning to swim as an adult", "water"), ("a lost umbrella", "umbrella"),
             ("a small town library", "book"), ("the first snowfall", "snow")]
    for i, (topic, word) in enumerate(prose):
        form = ["Write three sentences about {t}.", "Write a short paragraph about {t}.", "Describe {t} in two sentences."][i % 3]
        out.append(dict(domain="prose", prompt=form.format(t=topic), check=dict(type="contains_word", word=word)))
    for i in range(26):
        kind = i % 5
        a, b, c = r.randint(12, 97), r.randint(3, 29), r.randint(2, 9)
        if kind == 0: p, ans = f"What is {a} * {b} + {c}? Answer with the number only.", a * b + c
        elif kind == 1: p, ans = f"A box holds {b} rows of {c} jars, and {a % b} jars are taken out. How many jars are left? Answer with the number only.", b * c - a % b
        elif kind == 2: p, ans = f"What is the remainder when {a * 7 + c} is divided by {b}? Answer with the number only.", (a * 7 + c) % b
        elif kind == 3: p, ans = f"A train travels {a} km in {c} hours at a constant speed and then {b} km more at the same speed. Rounded down to a whole number of hours, how long does the whole trip take? Answer with the number only.", (a + b) * c // a
        else: p, ans = f"What is the sum of the integers from 1 to {a}? Answer with the number only.", a * (a + 1) // 2
        out.append(dict(domain="math", prompt=p, check=dict(type="last_number", value=ans)))
    schema = ("CREATE TABLE staff (id INTEGER PRIMARY KEY, name TEXT, team TEXT, salary INTEGER, start_year INTEGER);\n"
              "CREATE TABLE teams (team TEXT PRIMARY KEY, floor INTEGER);")
    rows = ("INSERT INTO staff VALUES (1,'Ada','core',120,2019),(2,'Bo','web',95,2021),(3,'Cy','core',101,2020),"
            "(4,'Di','ops',88,2018),(5,'Ed','web',97,2022),(6,'Fay','ops',91,2021),(7,'Gus','core',130,2017);"
            "INSERT INTO teams VALUES ('core',3),('web',2),('ops',1);")
    sqlq = [("the names of staff on the core team, sorted by name", "SELECT name FROM staff WHERE team='core' ORDER BY name"),
            ("the number of staff on each team as (team, count), sorted by team", "SELECT team, COUNT(*) FROM staff GROUP BY team ORDER BY team"),
            ("the highest salary", "SELECT MAX(salary) FROM staff"),
            ("the names of staff who started before 2020, sorted by start_year", "SELECT name FROM staff WHERE start_year < 2020 ORDER BY start_year"),
            ("the average salary of the web team rounded to an integer", "SELECT CAST(ROUND(AVG(salary)) AS INTEGER) FROM staff WHERE team='web'"),
            ("each staff name with the floor of their team, sorted by name", "SELECT s.name, t.floor FROM staff s JOIN teams t ON s.team=t.team ORDER BY s.name"),
            ("the teams whose total salary exceeds 200, sorted by team", "SELECT team FROM staff GROUP BY team HAVING SUM(salary) > 200 ORDER BY team"),
            ("the name of the staff member with the lowest salary", "SELECT name FROM staff ORDER BY salary LIMIT 1"),
            ("the number of staff earning at least 100", "SELECT COUNT(*) FROM staff WHERE salary >= 100"),
            ("the distinct start years, ascending", "SELECT DISTINCT start_year FROM staff ORDER BY start_year"),
            ("the names of staff on floor 1, sorted by name", "SELECT s.name FROM staff s JOIN teams t ON s.team=t.team WHERE t.floor=1 ORDER BY s.name"),
            ("the total salary of all staff", "SELECT SUM(salary) FROM staff"),
            ("the names of staff whose name has exactly two letters, sorted", "SELECT name FROM staff WHERE LENGTH(name)=2 ORDER BY name")]
    for i in range(26):
        desc, ref = sqlq[i % len(sqlq)]
        form = "Using SQLite, write one query that returns {d}." if i < 13 else "Give a single SQLite SELECT statement for {d}. Reply with the SQL only."
        out.append(dict(domain="sql", prompt=f"{schema}\n\n{form.format(d=desc)}", check=dict(type="sql_rows", schema=schema, rows=rows, reference=ref)))
    shell = [("What does `echo $((6 * 7))` print in bash?", "42"), ("What does `printf 'a\\nb\\nc\\n' | wc -l` print?", "3"),
             ("What does `basename /usr/local/lib/libz.so` print?", "libz.so"), ("What does `dirname /var/log/syslog` print?", "/var/log"),
             ("What does `echo hello | tr a-z A-Z` print?", "HELLO"), ("What does `seq 3 | paste -sd+ | bc` print?", "6"),
             ("What does `echo 'a,b,c' | cut -d, -f2` print?", "b"), ("What does `printf '%05d' 42` print?", "00042"),
             ("What does `echo abcdef | rev` print?", "fedcba"), ("What exit status does `false` return in bash?", "1"),
             ("What does `expr 17 % 5` print?", "2"), ("What does `echo ${#HOME}` print when HOME is /home/al?", "8"),
             ("Which command lists the files of the current directory, including hidden ones, one per line? Give the command only.", "ls -A"),
             ("Which command counts the lines of notes.txt? Give the command only.", "wc -l"),
             ("Which command prints the last 5 lines of app.log? Give the command only.", "tail -n 5"),
             ("Which command makes the directory a/b/c with its parents? Give the command only.", "mkdir -p"),
             ("Which command searches for the word TODO in every .py file under src recursively? Give the command only.", "grep -r"),
             ("What does `echo $((2 ** 10))` print in bash?", "1024"), ("What does `printf 'x\\ny\\n' | sort -r | head -1` print?", "y"),
             ("What does `echo one two three | awk '{print $2}'` print?", "two"), ("What does `echo 'a  b' | tr -s ' '` print?", "a b"),
             ("Which command prints one total for the disk usage of the folder data, with sizes such as 4.0K or 1.2M? Give the command only.", "du -sh"),
             ("What does `test 3 -lt 5 && echo yes || echo no` print?", "yes"), ("What does `echo $((7 / 2))` print in bash?", "3"),
             ("What does `printf '%s-' a b c` print?", "a-b-c-")]
    for p, ans in shell:
        out.append(dict(domain="shell", prompt=p, check=dict(type="contains", text=ans)))
    pyt = [("Write a Python function `area(w, h)` that returns the area of a w by h rectangle.", "area", [((3, 4), 12), ((0, 5), 0), ((7, 1), 7)]),
           ("Write a Python function `shout(s)` that returns s in uppercase followed by '!'.", "shout", [(("hi",), "HI!"), (("",), "!"), (("a b",), "A B!")]),
           ("Write a Python function `evens(n)` that returns the list of even numbers from 0 up to n inclusive.", "evens", [((4,), [0, 2, 4]), ((0,), [0]), ((5,), [0, 2, 4])]),
           ("Write a Python function `initials(name)` that returns the first letters of the space-separated words of name, uppercased and joined.", "initials", [(("ada lovelace",), "AL"), (("x",), "X"), (("grace b hopper",), "GBH")]),
           ("Write a Python function `celsius(f)` that converts an integer Fahrenheit temperature to Celsius, rounded to the nearest integer with round().", "celsius", [((212,), 100), ((32,), 0), ((50,), 10)]),
           ("Write a Python function `count_char(s, c)` that returns how many times the character c occurs in s.", "count_char", [(("banana", "a"), 3), (("", "x"), 0), (("aaa", "b"), 0)]),
           ("Write a Python function `swap_pair(p)` that takes a 2-element list and returns it reversed as a new list.", "swap_pair", [(([1, 2],), [2, 1]), ((["a", "b"],), ["b", "a"]), (([0, 0],), [0, 0])]),
           ("Write a Python function `bigger(a, b)` that returns the larger of two integers.", "bigger", [((3, 9), 9), ((-1, -5), -1), ((4, 4), 4)]),
           ("Write a Python function `repeat_word(w, n)` that returns w repeated n times separated by single spaces.", "repeat_word", [(("go", 3), "go go go"), (("x", 1), "x"), (("ab", 2), "ab ab")]),
           ("Write a Python function `square_all(xs)` that returns a list of the squares of the integers in xs.", "square_all", [(([1, 2, 3],), [1, 4, 9]), (([],), []), (([-2],), [4])]),
           ("Write a Python function `is_even(n)` that returns True when n is even.", "is_even", [((2,), True), ((7,), False), ((0,), True)]),
           ("Write a Python function `join_path(a, b)` that joins two path parts with exactly one '/' between them, where a may end with '/'.", "join_path", [(("usr", "bin"), "usr/bin"), (("usr/", "bin"), "usr/bin"), (("a", "b"), "a/b")]),
           ("Write a Python function `total_price(items)` that sums the 'price' fields of a list of dicts.", "total_price", [(([{"price": 2}, {"price": 3}],), 5), (([],), 0), (([{"price": 7}],), 7)])]
    for i in range(25):
        p, fn, tests = pyt[i % len(pyt)]
        if i >= len(pyt): p = p.replace("Write a Python function", "Implement in Python the function")
        out.append(dict(domain="python", prompt=p, check=dict(type="py_tests", fn=fn, tests=[dict(args=repr(a), expect=repr(e)) for a, e in tests])))
    assert len(out) == 128, len(out)
    return [dict(id=f"guard/{i:03d}/{g['domain']}", split="guard", **g) for i, g in enumerate(out)]


def extract_code(text):
    m = re.findall(r"```[\w+-]*[ \t]*\n(.*?)```", text, re.S)       # a fence with any tag (python, sql, ...) or none
    return m[-1] if m else text


def check_guard(task, output):
    """pass or fail of one guard prompt's output text"""
    c = task["check"]
    if c["type"] == "contains_word": return re.search(rf"\b{re.escape(c['word'])}", output, re.I) is not None
    if c["type"] == "contains": return c["text"] in output
    if c["type"] == "last_number":
        nums = re.findall(r"-?\d[\d,]*", output)
        return bool(nums) and int(nums[-1].replace(",", "")) == c["value"]
    if c["type"] == "sql_rows":
        import sqlite3
        sql = extract_code(output).strip().rstrip(";")
        if not re.match(r"(?is)^\s*(select|with)\b", sql) or ";" in sql: return False
        db = sqlite3.connect(":memory:")
        db.executescript(c["schema"] + c["rows"])
        try:
            got = db.execute(sql).fetchall()
        except sqlite3.Error:
            return False
        return got == db.execute(c["reference"]).fetchall()
    if c["type"] == "py_tests":
        [r] = sandbox([(extract_code(output), c["fn"], [t["args"] for t in c["tests"]])])
        return "res" in r and all("r" in g and same(ast.literal_eval(g["r"]), ast.literal_eval(t["expect"])) for g, t in zip(r["res"], c["tests"]))
    raise ValueError(c["type"])


def grade_tasks(tasks, answers, jobs=4):
    """dev tasks: the answer's code against the hidden tests; guard prompts: their check. Sandboxed code runs in
    batches of 32, so a run of 256 tasks takes seconds, and one endless answer spoils no other"""
    out, py = {}, []
    for t in tasks:
        a = answers.get(t["id"])
        if a is None: out[t["id"]] = False
        elif t["split"] != "guard": py.append((t["id"], extract_code(a), t["fn"], t["tests"]))
        elif t["check"]["type"] == "py_tests": py.append((t["id"], extract_code(a), t["check"]["fn"], t["check"]["tests"]))
        else: out[t["id"]] = check_guard(t, a)
    chunks = [py[i:i + 32] for i in range(0, len(py), 32)]
    with ThreadPoolExecutor(jobs) as ex:
        res = list(ex.map(lambda c: sandbox([(code, fn, [x["args"] for x in tests]) for _, code, fn, tests in c]), chunks))
    for c, rs in zip(chunks, res):
        for (tid, _, _, tests), r in zip(c, rs):
            out[tid] = "res" in r and len(r["res"]) == len(tests) and all(
                "r" in g and same(ast.literal_eval(g["r"]), ast.literal_eval(x["expect"])) for g, x in zip(r["res"], tests))
    return {t["id"]: out[t["id"]] for t in tasks}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def screen_rows(ix, rows):
    """the rows the contamination screen passes, and the families of the rows it refuses"""
    keep, dropped = [], {}
    for r in rows:
        if ix is not None and ix.screen(r): dropped[r["family"]] = dropped.get(r["family"], 0) + 1
        else: keep.append(r)
    return keep, dropped


def gen(out, seed, jobs, variants, index):
    sys.path.insert(0, HERE)
    import pod_scrub
    ix = pod_scrub.Index(index)
    os.makedirs(out, exist_ok=True)
    train = [f for f in FAMS if f.split == T]
    dev = [f for f in FAMS if f.split == D]
    assert not {f.name for f in train} & {f.name for f in dev}
    with ThreadPoolExecutor(jobs) as ex:
        tr = list(ex.map(lambda f: family_trajectories(f, seed, variants), train))
        dv = list(ex.map(lambda f: dev_tasks(f, seed), dev))
    broken = {f.name: b for f, (_, b) in zip(train, tr) if b}
    broken.update({f.name: b for f, (_, b) in zip(dev, dv) if b})
    made = [t for ts, _ in tr for t in ts]
    rows, drop_train = screen_rows(ix, made)
    # Dev-Ratchet-256: round robin over the dev families, synthesis first, of the tasks the screen passes
    pools, drop_dev, dev_made = [], {}, 0
    for ts, _ in dv:
        dev_made += len(ts)
        k, d = screen_rows(ix, ts)
        pools.append(k)
        for f, n in d.items(): drop_dev[f] = drop_dev.get(f, 0) + n
    devrows, i = [], 0
    while len(devrows) < 256 and any(pools):
        p = pools[i % len(pools)]
        if p: devrows.append(p.pop(0))
        i += 1
    guard = guard_prompts(seed)
    gk, gd = screen_rows(ix, [dict(g, family=g["domain"]) for g in guard])
    files = {"py-train.jsonl": rows, "dev-ratchet-256.jsonl": devrows, "guard-128.jsonl": guard}
    for n, rs in files.items(): write_jsonl(os.path.join(out, n), rs)
    ops = {}
    for t in rows: ops[t["op"]] = ops.get(t["op"], 0) + 1
    rep = dict(schema="datum-pod-pyfuzz-1", seed=seed, variants=variants, train_families=len(train), dev_families=len(dev),
               index=ix.head["index_sha256"], generated=dict(train=len(made), dev=dev_made, guard=len(guard)),
               refused_by_screen=dict(train=drop_train, dev=drop_dev, guard=gd),
               counts={n: len(rs) for n, rs in files.items()}, train_ops=dict(sorted(ops.items())),
               train_families_kept=len({t["family"] for t in rows}), dev_families_kept=len({t["family"] for t in devrows}),
               dev_kinds={k: sum(1 for t in devrows if t["kind"] == k) for k in ("synth", "repair")},
               guard_domains={d: sum(1 for g in guard if g["domain"] == d) for d in ("prose", "math", "sql", "shell", "python")},
               references_failing_oracle=broken, sandbox=net_isolation(),
               files={n: sha_file(os.path.join(out, n)) for n in files})
    with open(os.path.join(out, "py-gen.json"), "w") as f: json.dump(rep, f, indent=1, sort_keys=True); f.write("\n")
    print(json.dumps(rep["counts"]), "generated", json.dumps(rep["generated"]), "references failing their oracle:", broken or "none")
    ok = not broken and len(rows) >= 2000 and len(devrows) == 256 and not gd
    if not ok: print("refused: fewer than 2,000 train trajectories, fewer than 256 dev tasks, a guard prompt hit, or a broken reference")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("gen"); a.add_argument("out"); a.add_argument("--index", required=True, help="pod_scrub.py index")
    a.add_argument("--seed", type=int, default=20261218); a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--variants", type=int, default=12)
    a = sub.add_parser("selfcheck"); a.add_argument("--seed", type=int, default=20261218)
    a = sub.add_parser("grade"); a.add_argument("tasks"); a.add_argument("answers")
    a = ap.parse_args()
    if a.cmd == "selfcheck": return 1 if selfcheck(a.seed) else 0
    if a.cmd == "gen": return gen(a.out, a.seed, a.jobs, a.variants, a.index)
    if a.cmd == "grade":
        tasks = [json.loads(l) for l in open(a.tasks) if l.strip()]
        ans = {r["id"]: r["output"] for r in (json.loads(l) for l in open(a.answers) if l.strip())}
        for k, v in grade_tasks(tasks, ans).items(): print(json.dumps(dict(id=k, passed=v)))
        return 0


if __name__ == "__main__":
    sys.exit(main())
