#!/usr/bin/env python3
"""Datum Pods cint-systems curriculum (DP-3, spec section 4 tier 1): first-party cint task families verified by
cintc and the SIR interpreter (cint-interp, interp/cint_interp.h), with counterfactual repairs and the sealed
cint-bench-64 exam.

  pod_cintgen.py build CINT_TREE OUT
      bootstraps cint (tools/cint_bootstrap.py --leg gcc, CINT_BUILD=OUT) and builds OUT/interp/cint-interp from the
      tree's interp/ and rt/ sources; writes OUT/build.json (cint --version, the tree's TOOL_VERSION).
  pod_cintgen.py gen OUT --build B --index INDEX.npz [--seed S] [--jobs J] [--variants V]
      OUT/cint-train.jsonl   repair trajectories (spec, broken program, the witness cintc or the interpreter gives:
                             a compile diagnostic, a runtime fault such as E_OVERFLOW or E_BOUNDS, or a wrong line)
                             -> the verified fix, and synthesis trajectories (spec -> verified program)
      OUT/cint-bench-64.jsonl  64 synthesis tasks of families disjoint from the train families, each with its
                             hidden harness and expected output: the sealed exam (its SHA-256 is in the receipt)
      OUT/cint-gen.json      counts, outcomes by kind, the build, the digest of every file
  pod_cintgen.py grade TASKS.jsonl ANSWERS.jsonl --build B
      compiles and runs each answer's code with its task's hidden harness; one JSON line a task

A family is a function in the subset cintc 0.3.3 compiles (docs/cint/PRIMER.md), a Python oracle written apart
from it, and an input generator weighted to the boundaries (empty arrays, one element, I32 and I64 extremes,
negative operands of / and %, leap years). A program is the function plus a main that calls it on each test
vector into a local and prints the local. A mutant (range made inclusive, comparison boundary, widening dropped,
accumulator narrowed, initializer dropped, guard dropped, built-in name, chained comparison, parentheses dropped,
truncating division made floor division, braces dropped, non-Bool condition, wrapping operator made checked,
parameter written) is kept when cintc or the interpreter tells it from the fix; an equivalent mutant, and one
that does not end within 3 s, is dropped. Seeds come from SHA-256 of names, so two runs give the same bytes."""
import argparse, hashlib, json, os, random, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
I64MAX, I32MAX = 2 ** 63 - 1, 2 ** 31 - 1
ASCII = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789.,-!?"


# ---- inputs ----
def ivals(r, lo=-50, hi=50, n=8, big=0):
    c = r.random()
    if c < 0.1: return []
    if c < 0.16: return [0]
    if c < 0.22: return [r.randint(lo, hi)]
    xs = [r.randint(lo, hi) for _ in range(r.randint(2, n))]
    if r.random() < 0.25: xs += xs[:2]
    if r.random() < 0.2: xs.sort()
    if big and r.random() < 0.3: xs = [r.choice([big, -big, big - 1, 1, 0]) for _ in xs]
    return xs


def ival(r, lo=-50, hi=50, extra=()):
    return r.choice([0, 1, -1, lo, hi, *extra]) if r.random() < 0.3 else r.randint(lo, hi)


def text(r, alpha=ASCII, n=14):
    if r.random() < 0.15: return ""
    if r.random() < 0.15: return r.choice(["a", " ", "  ", "aa", "a b", "ab ba", "noon", "Hello World", " x "])
    return "".join(r.choice(alpha) for _ in range(r.randint(1, n)))


# ---- families: kinds of the parameters, the result, the code (FN is the name), the oracle, the inputs ----
class Fam:
    def __init__(self, split, names, kinds, res, desc, code, oracle, gen):
        self.split, self.names = split, names.split("|")
        self.kinds, self.res = kinds.split(), res
        self.desc, self.code, self.oracle, self.gen = desc, code.strip("\n"), oracle, gen
        self.name = self.names[0]


def py_div_trunc(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def o_runs(xs):
    best, cur = 0, 0
    for i, x in enumerate(xs):
        cur = cur + 1 if i and x == xs[i - 1] else 1
        best = max(best, cur)
    return best


def o_weekday(y, m, d):
    import datetime
    return datetime.date(y, m, d).isoweekday() % 7


def o_mdays(y, m):
    import calendar
    return calendar.monthrange(y, m)[1]


def o_fnv(bs):
    h = 2166136261
    for b in bs: h = ((h ^ b) * 16777619) % 2 ** 32
    return h


def o_balance(ops, start, low):
    b = start
    for x in ops:
        if b + x >= low: b += x
    return b


def o_collatz(n):
    k = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        k += 1
    return k


def o_fib(n):
    a, b = 0, 1
    for _ in range(n): a, b = b, a + b
    return a


def date(r):
    y = r.choice([1900, 2000, 2024, 2023, 2100, 1600, 1999]) if r.random() < 0.5 else r.randint(1583, 2400)
    m = r.choice([1, 2, 12]) if r.random() < 0.4 else r.randint(1, 12)
    return y, m, r.randint(1, o_mdays(y, m))


T, B = "train", "bench"
BENCH_VARIANTS, BENCH_PER = 6, 4      # 16 bench families x 4 screen-clean variants = 64
FAMS = [
    Fam(T, "total_i32|sum_wide|add_up", "i32[]", "i64",
        "Return the sum of the I32 values of xs as an I64; the sum of many large I32 values does not fit an I32.",
        """
I64 FN(in I32[_] xs) {
    I64 t = 0;
    for i in 0..len(xs) {
        t += xs[i] as I64;
    }
    return t;
}""", lambda xs: sum(xs), lambda r: (ivals(r, -1000, 1000, big=I32MAX),)),
    Fam(T, "first_max_index|argmax|peak_at", "i64[]", "i64",
        "Return the index of the first largest element of xs, or -1 when xs is empty.",
        """
I64 FN(in I64[_] xs) {
    if (len(xs) == 0) { return -1; }
    I64 best = 0;
    for i in 1..len(xs) {
        if (xs[i] > xs[best]) { best = i; }
    }
    return best;
}""", lambda xs: xs.index(max(xs)) if xs else -1, lambda r: (ivals(r, -9, 9),)),
    Fam(T, "count_above|tally_over|above_k", "i64[] i64", "i64",
        "Return how many elements of xs are strictly greater than k.",
        """
I64 FN(in I64[_] xs, I64 k) {
    I64 n = 0;
    for i in 0..len(xs) {
        if (xs[i] > k) { n += 1; }
    }
    return n;
}""", lambda xs, k: sum(1 for x in xs if x > k), lambda r: (ivals(r, -5, 5), ival(r, -5, 5))),
    Fam(T, "is_nondecreasing|sorted_up|in_order", "i64[]", "bool",
        "Return true when every element of xs is at least the one before it (empty and one-element arrays are in order).",
        """
Bool FN(in I64[_] xs) {
    for i in 1..len(xs) {
        if (xs[i - 1] > xs[i]) { return false; }
    }
    return true;
}""", lambda xs: all(a <= b for a, b in zip(xs, xs[1:])), lambda r: (ivals(r, -3, 3),)),
    Fam(T, "value_span|spread|max_minus_min", "i64[]", "i64",
        "Return the largest element of xs minus the smallest, or 0 when xs is empty.",
        """
I64 FN(in I64[_] xs) {
    if (len(xs) == 0) { return 0; }
    I64 lo = xs[0];
    I64 hi = xs[0];
    for i in 1..len(xs) {
        if (xs[i] < lo) { lo = xs[i]; }
        if (xs[i] > hi) { hi = xs[i]; }
    }
    return hi - lo;
}""", lambda xs: max(xs) - min(xs) if xs else 0, lambda r: (ivals(r, -10 ** 9, 10 ** 9),)),
    Fam(T, "mean_floor|average_down|floor_mean", "i64[]", "i64",
        "Return the mean of xs rounded down (toward negative infinity), or 0 when xs is empty.",
        """
I64 FN(in I64[_] xs) {
    if (len(xs) == 0) { return 0; }
    I64 t = 0;
    for i in 0..len(xs) {
        t += xs[i];
    }
    return t / len(xs);
}""", lambda xs: sum(xs) // len(xs) if xs else 0, lambda r: (ivals(r, -100, 100),)),
    Fam(T, "mean_toward_zero|average_trunc|trunc_mean", "i64[]", "i64",
        "Return the mean of xs rounded toward zero, as C's integer division does, or 0 when xs is empty.",
        """
I64 FN(in I64[_] xs) {
    if (len(xs) == 0) { return 0; }
    I64 t = 0;
    for i in 0..len(xs) {
        t += xs[i];
    }
    return div_trunc(t, len(xs));
}""", lambda xs: py_div_trunc(sum(xs), len(xs)) if xs else 0, lambda r: (ivals(r, -100, 100),)),
    Fam(T, "count_within|in_band|between_count", "i64[] i64 i64", "i64",
        "Return how many elements x of xs satisfy lo <= x <= hi.",
        """
I64 FN(in I64[_] xs, I64 lo, I64 hi) {
    I64 n = 0;
    for i in 0..len(xs) {
        if (lo <= xs[i] && xs[i] <= hi) { n += 1; }
    }
    return n;
}""", lambda xs, lo, hi: sum(1 for x in xs if lo <= x <= hi), lambda r: (ivals(r, -6, 6), ival(r, -6, 6), ival(r, -6, 6))),
    Fam(T, "digit_count|num_digits|decimal_width", "i64", "i64",
        "Return how many decimal digits n has, ignoring its sign; 0 has one digit. n is above I64.min.",
        """
I64 FN(I64 n) {
    I64 m = abs(n);
    I64 d = 1;
    while (m >= 10) {
        m = m / 10;
        d += 1;
    }
    return d;
}""", lambda n: len(str(abs(n))), lambda r: (ival(r, -10 ** 12, 10 ** 12, (9, 10, 99, 100, -10, I64MAX)),)),
    Fam(T, "gcd_of|common_factor|euclid", "i64 i64", "i64",
        "Return the greatest common divisor of |a| and |b| (gcd(0, 0) is 0). Neither is I64.min.",
        """
I64 FN(I64 a, I64 b) {
    I64 x = abs(a);
    I64 y = abs(b);
    while (y != 0) {
        I64 t = x % y;
        x = y;
        y = t;
    }
    return x;
}""", lambda a, b: __import__("math").gcd(a, b), lambda r: (ival(r, -500, 500, (0,)), ival(r, -500, 500, (0,)))),
    Fam(T, "pow_mod|mod_power|modexp", "i64 i64 i64", "i64",
        "Return b to the power e modulo m, for b >= 0, e >= 0 and 1 <= m <= 3000000000.",
        """
I64 FN(I64 b, I64 e, I64 m) {
    I64 r = 1 % m;
    I64 x = b % m;
    I64 k = e;
    while (k > 0) {
        if (k % 2 == 1) { r = r * x % m; }
        x = x * x % m;
        k = k / 2;
    }
    return r;
}""", lambda b, e, m: pow(b, e, m), lambda r: (r.randint(0, 10 ** 9), r.choice([0, 1, 2, 63, 64]) if r.random() < 0.3 else r.randint(0, 10 ** 6), r.choice([1, 2, 3000000000, 1000000007, 97]))),
    Fam(T, "vowel_count|vowels_in|count_aeiou", "u8[]", "i64",
        "Return how many bytes of the ASCII text s are one of a, e, i, o, u (lowercase only).",
        """
I64 FN(in U8[_] s) {
    I64 n = 0;
    for i in 0..len(s) {
        U8 c = s[i];
        if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') { n += 1; }
    }
    return n;
}""", lambda s: sum(1 for c in s if c in "aeiou"), lambda r: (text(r),)),
    Fam(T, "word_count|count_words|words_in", "u8[]", "i64",
        "Return how many words the ASCII text s holds, where words are maximal runs of bytes other than the space.",
        """
I64 FN(in U8[_] s) {
    I64 n = 0;
    Bool inside = false;
    for i in 0..len(s) {
        if (s[i] == ' ') {
            inside = false;
        } else {
            if (!inside) { n += 1; }
            inside = true;
        }
    }
    return n;
}""", lambda s: len(s.split(" ")) - s.split(" ").count(""), lambda r: (text(r, "ab  ", 12),)),
    Fam(T, "byte_checksum|sum_mod_256|check_byte", "u8[]", "i64",
        "Return the sum of the bytes of s modulo 256, accumulating in a U8 that wraps.",
        """
I64 FN(in U8[_] s) {
    U8 c = 0;
    for i in 0..len(s) {
        c = c +% s[i];
    }
    return c as I64;
}""", lambda s: sum(s.encode()) % 256, lambda r: (text(r, "z~|xyw", 30),)),
    Fam(T, "fnv1a|hash32|fnv_hash", "u8[]", "i64",
        "Return the 32-bit FNV-1a hash of the bytes of s (offset 2166136261, prime 16777619), computed in U32 arithmetic that wraps.",
        """
I64 FN(in U8[_] s) {
    U32 h = 2166136261;
    for i in 0..len(s) {
        h = h ^ (s[i] as U32);
        h = h *% 16777619;
    }
    return h as I64;
}""", lambda s: o_fnv(s.encode()), lambda r: (text(r),)),
    Fam(T, "distinct_sorted|unique_count|count_unique_sorted", "i64[]", "i64",
        "xs is sorted ascending. Return how many distinct values it holds.",
        """
I64 FN(in I64[_] xs) {
    if (len(xs) == 0) { return 0; }
    I64 n = 1;
    for i in 1..len(xs) {
        if (xs[i] != xs[i - 1]) { n += 1; }
    }
    return n;
}""", lambda xs: len(set(xs)), lambda r: (sorted(ivals(r, -3, 3)),)),
    Fam(T, "longest_run|max_streak|run_length_max", "i64[]", "i64",
        "Return the length of the longest block of equal neighboring elements of xs (0 when xs is empty).",
        """
I64 FN(in I64[_] xs) {
    if (len(xs) == 0) { return 0; }
    I64 best = 1;
    I64 cur = 1;
    for i in 1..len(xs) {
        if (xs[i] == xs[i - 1]) {
            cur += 1;
        } else {
            cur = 1;
        }
        if (cur > best) { best = cur; }
    }
    return best;
}""", o_runs, lambda r: (ivals(r, -1, 1),)),
    Fam(T, "dot_prefix|dot_product|inner_sum", "i64[] i64[]", "i64",
        "Return the sum of a[i] * b[i] over the indices both arrays have.",
        """
I64 FN(in I64[_] a, in I64[_] b) {
    I64 n = len(a);
    if (len(b) < n) { n = len(b); }
    I64 t = 0;
    for i in 0..n {
        t += a[i] * b[i];
    }
    return t;
}""", lambda a, b: sum(x * y for x, y in zip(a, b)), lambda r: (ivals(r, -1000, 1000), ivals(r, -1000, 1000))),
    Fam(T, "find_index|position_of|index_of", "i64[] i64", "i64",
        "Return the index of the first element of xs equal to v, or -1 when there is none.",
        """
I64 FN(in I64[_] xs, I64 v) {
    for i in 0..len(xs) {
        if (xs[i] == v) { return i; }
    }
    return -1;
}""", lambda xs, v: xs.index(v) if v in xs else -1, lambda r: (ivals(r, -3, 3), ival(r, -3, 3))),
    Fam(T, "pairs_summing|pair_count|two_sum_count", "i64[] i64", "i64",
        "Return how many index pairs i < j have xs[i] + xs[j] == k.",
        """
I64 FN(in I64[_] xs, I64 k) {
    I64 n = 0;
    for i in 0..len(xs) {
        for j in i + 1..len(xs) {
            if (xs[i] + xs[j] == k) { n += 1; }
        }
    }
    return n;
}""", lambda xs, k: sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[i] + xs[j] == k), lambda r: (ivals(r, -4, 4), ival(r, -4, 4))),
    Fam(T, "apply_ledger|run_balance|ledger_end", "i64[] i64 i64", "i64",
        "Starting from balance start, apply each amount of ops in order (deposits are positive, withdrawals negative), skipping any amount that would leave the balance below low. Return the final balance.",
        """
I64 FN(in I64[_] ops, I64 start, I64 low) {
    I64 b = start;
    for i in 0..len(ops) {
        if (b + ops[i] >= low) { b += ops[i]; }
    }
    return b;
}""", o_balance, lambda r: (ivals(r, -50, 50), ival(r, 0, 100), ival(r, -20, 20))),
    Fam(T, "f_to_c_trunc|fahrenheit_c|to_celsius", "i64", "i64",
        "Return (f - 32) * 5 / 9 for the Fahrenheit temperature f, with the division rounded toward zero.",
        """
I64 FN(I64 f) {
    return div_trunc((f - 32) * 5, 9);
}""", lambda f: py_div_trunc((f - 32) * 5, 9), lambda r: (ival(r, -500, 500, (32, 31, 33, -40, 0)),)),
    Fam(T, "int_sqrt|floor_root|isqrt_loop", "i64", "i64",
        "Return the largest r with r * r <= n, for 0 <= n <= 1000000, by counting up.",
        """
I64 FN(I64 n) {
    I64 r = 0;
    while ((r + 1) * (r + 1) <= n) {
        r += 1;
    }
    return r;
}""", lambda n: __import__("math").isqrt(n), lambda r: (r.choice([0, 1, 2, 3, 4, 15, 16, 17, 1000000]) if r.random() < 0.4 else r.randint(0, 1000000),)),
    Fam(T, "popcount|bit_count|ones", "i64", "i64",
        "Return how many bits of the non-negative n are 1.",
        """
I64 FN(I64 n) {
    I64 m = n;
    I64 c = 0;
    while (m != 0) {
        c += m & 1;
        m = m >> 1;
    }
    return c;
}""", lambda n: bin(n).count("1"), lambda r: (r.choice([0, 1, 2, 3, 255, 256, I64MAX]) if r.random() < 0.4 else r.randint(0, 10 ** 15),)),
    Fam(T, "reverse_number|digits_reversed|flip_number", "i64", "i64",
        "Return the number whose decimal digits are those of the non-negative n in reverse order (leading zeros vanish); n <= 10^17.",
        """
I64 FN(I64 n) {
    I64 m = n;
    I64 rev = 0;
    while (m > 0) {
        rev = rev * 10 + m % 10;
        m = m / 10;
    }
    return rev;
}""", lambda n: int(str(n)[::-1]), lambda r: (r.choice([0, 1, 10, 100, 120, 7]) if r.random() < 0.3 else r.randint(0, 10 ** 17),)),
    Fam(T, "is_leap|leap_year|gregorian_leap", "i64", "bool",
        "Return true when y is a Gregorian leap year: divisible by 4 and not by 100, or divisible by 400.",
        """
Bool FN(I64 y) {
    return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
}""", lambda y: (y % 4 == 0 and y % 100 != 0) or y % 400 == 0, lambda r: (r.choice([1900, 2000, 2100, 2400, 1996, 2023, 0, -4, -100]) if r.random() < 0.5 else r.randint(-3000, 3000),)),
    Fam(T, "month_length|days_in_month|mdays", "i64 i64", "i64",
        "Return the number of days of month m (1 to 12) of the Gregorian year y.",
        """
I64 FN(I64 y, I64 m) {
    if (m == 2) {
        if ((y % 4 == 0 && y % 100 != 0) || y % 400 == 0) { return 29; }
        return 28;
    }
    if (m == 4 || m == 6 || m == 9 || m == 11) { return 30; }
    return 31;
}""", o_mdays, lambda r: date(r)[:2]),
    Fam(T, "manhattan|taxicab|grid_distance", "i64 i64 i64 i64", "i64",
        "Return |x1 - x2| + |y1 - y2|.",
        """
I64 FN(I64 x1, I64 y1, I64 x2, I64 y2) {
    return abs(x1 - x2) + abs(y1 - y2);
}""", lambda a, b, c, d: abs(a - c) + abs(b - d), lambda r: tuple(ival(r, -10 ** 6, 10 ** 6) for _ in range(4))),
    Fam(T, "ring_step|wrap_index|cyclic_next", "i64 i64 i64", "i64",
        "Return the slot reached from slot i by k steps on a ring of n >= 1 slots numbered 0 to n - 1; i and k may be negative.",
        """
I64 FN(I64 i, I64 k, I64 n) {
    return (i + k) % n;
}""", lambda i, k, n: (i + k) % n, lambda r: (ival(r, -20, 20), ival(r, -50, 50), r.choice([1, 2, 3, 7, 12]))),
    Fam(T, "clamp_sum|bounded_total|sum_clamped", "i64[] i64 i64", "i64",
        "Return the sum of the elements of xs after clamping each to lo..hi (lo <= hi).",
        """
I64 FN(in I64[_] xs, I64 lo, I64 hi) {
    I64 t = 0;
    for i in 0..len(xs) {
        I64 v = xs[i];
        if (v < lo) { v = lo; }
        if (v > hi) { v = hi; }
        t += v;
    }
    return t;
}""", lambda xs, lo, hi: sum(min(max(x, lo), hi) for x in xs), lambda r: (ivals(r, -20, 20),) + tuple(sorted((ival(r, -10, 10), ival(r, -10, 10))))),
    Fam(T, "last_index|rfind|final_index", "i64[] i64", "i64",
        "Return the index of the last element of xs equal to v, or -1 when there is none.",
        """
I64 FN(in I64[_] xs, I64 v) {
    I64 i = len(xs) - 1;
    while (i >= 0) {
        if (xs[i] == v) { return i; }
        i -= 1;
    }
    return -1;
}""", lambda xs, v: max([i for i, x in enumerate(xs) if x == v], default=-1), lambda r: (ivals(r, -3, 3), ival(r, -3, 3))),
    # ---- cint-bench-64 families: disjoint from the train families ----
    Fam(B, "first_min_index|argmin|low_at", "i64[]", "i64",
        "Return the index of the first smallest element of xs, or -1 when xs is empty.", """
I64 FN(in I64[_] xs) {
    if (len(xs) == 0) { return -1; }
    I64 best = 0;
    for i in 1..len(xs) {
        if (xs[i] < xs[best]) { best = i; }
    }
    return best;
}""", lambda xs: xs.index(min(xs)) if xs else -1, lambda r: (ivals(r, -9, 9),)),
    Fam(B, "tally_evens|evens|even_tally", "i64[]", "i64",
        "Return how many elements of xs are even (negative ones included).", """
I64 FN(in I64[_] xs) {
    I64 n = 0;
    for i in 0..len(xs) {
        if (xs[i] % 2 == 0) { n += 1; }
    }
    return n;
}""", lambda xs: sum(1 for x in xs if x % 2 == 0), lambda r: (ivals(r, -9, 9),)),
    Fam(B, "all_positive|every_positive|strictly_positive", "i64[]", "bool",
        "Return true when every element of xs is greater than zero (true for an empty array).", """
Bool FN(in I64[_] xs) {
    for i in 0..len(xs) {
        if (xs[i] <= 0) { return false; }
    }
    return true;
}""", lambda xs: all(x > 0 for x in xs), lambda r: (ivals(r, -2, 5),)),
    Fam(B, "abs_total_i32|magnitude_sum|sum_of_abs", "i32[]", "i64",
        "Return the sum of the absolute values of the I32 elements of xs, as an I64.", """
I64 FN(in I32[_] xs) {
    I64 t = 0;
    for i in 0..len(xs) {
        t += abs(xs[i] as I64);
    }
    return t;
}""", lambda xs: sum(abs(x) for x in xs), lambda r: (ivals(r, -1000, 1000, big=I32MAX),)),
    Fam(B, "count_byte|byte_tally|occurrences_of", "u8[] u8", "i64",
        "Return how many bytes of s equal c.", """
I64 FN(in U8[_] s, U8 c) {
    I64 n = 0;
    for i in 0..len(s) {
        if (s[i] == c) { n += 1; }
    }
    return n;
}""", lambda s, c: s.encode().count(c), lambda r: (text(r, "aab ", 10), r.choice([97, 98, 32, 122]))),
    Fam(B, "byte_palindrome|mirror_bytes|reads_back", "u8[]", "bool",
        "Return true when the bytes of s read the same backwards.", """
Bool FN(in U8[_] s) {
    I64 n = len(s);
    for i in 0..n / 2 {
        if (s[i] != s[n - 1 - i]) { return false; }
    }
    return true;
}""", lambda s: s == s[::-1], lambda r: ((lambda t: t + t[::-1][r.randint(0, 1):])(text(r, "ab", 4)) if r.random() < 0.6 else text(r, "ab", 5),)),
    Fam(B, "lcm_of|least_multiple|common_multiple", "i64 i64", "i64",
        "Return the least common multiple of the positive a and b (each at most 10^6).", """
I64 FN(I64 a, I64 b) {
    I64 x = a;
    I64 y = b;
    while (y != 0) {
        I64 t = x % y;
        x = y;
        y = t;
    }
    return a / x * b;
}""", lambda a, b: a * b // __import__("math").gcd(a, b), lambda r: tuple(r.choice([1, 2, 3, 10 ** 6]) if r.random() < 0.3 else r.randint(1, 10 ** 6) for _ in range(2))),
    Fam(B, "digit_total|sum_of_digits|digits_added", "i64", "i64",
        "Return the sum of the decimal digits of the non-negative n.", """
I64 FN(I64 n) {
    I64 m = n;
    I64 t = 0;
    while (m > 0) {
        t += m % 10;
        m = m / 10;
    }
    return t;
}""", lambda n: sum(map(int, str(n))), lambda r: (r.randint(0, I64MAX) if r.random() < 0.3 else r.randint(0, 10 ** 6),)),
    Fam(B, "collatz_steps|hailstone_length|steps_to_one", "i64", "i64",
        "Return how many steps take n >= 1 to 1, where a step halves an even number and maps an odd x to 3x + 1.", """
I64 FN(I64 n) {
    I64 m = n;
    I64 k = 0;
    while (m != 1) {
        if (m % 2 == 0) { m = m / 2; } else { m = 3 * m + 1; }
        k += 1;
    }
    return k;
}""", o_collatz, lambda r: (r.choice([1, 2, 3, 27, 97]) if r.random() < 0.3 else r.randint(1, 10 ** 5),)),
    Fam(B, "largest_step|max_jump|biggest_gap", "i64[]", "i64",
        "Return the largest |xs[i + 1] - xs[i]| over neighbors, or 0 when xs has fewer than two elements.", """
I64 FN(in I64[_] xs) {
    I64 best = 0;
    for i in 1..len(xs) {
        I64 d = abs(xs[i] - xs[i - 1]);
        if (d > best) { best = d; }
    }
    return best;
}""", lambda xs: max((abs(b - a) for a, b in zip(xs, xs[1:])), default=0), lambda r: (ivals(r, -100, 100),)),
    Fam(B, "inversions|out_of_order_pairs|inversion_count", "i64[]", "i64",
        "Return how many index pairs i < j have xs[i] > xs[j].", """
I64 FN(in I64[_] xs) {
    I64 n = 0;
    for i in 0..len(xs) {
        for j in i + 1..len(xs) {
            if (xs[i] > xs[j]) { n += 1; }
        }
    }
    return n;
}""", lambda xs: sum(1 for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[i] > xs[j]), lambda r: (ivals(r, -5, 5),)),
    Fam(B, "fib_mod|fibonacci_mod|fib_rem", "i64 i64", "i64",
        "Return the n-th Fibonacci number (F(0) = 0, F(1) = 1) modulo m, for n >= 0 and 1 <= m <= 10^9.", """
I64 FN(I64 n, I64 m) {
    I64 a = 0;
    I64 b = 1 % m;
    for i in 0..n {
        I64 c = (a + b) % m;
        a = b;
        b = c;
    }
    return a;
}""", lambda n, m: o_fib(n) % m,
        lambda r: (r.choice([0, 1, 2, 90]) if r.random() < 0.3 else r.randint(0, 5000), r.choice([1, 2, 10, 1000000007, 1000000000]))),
    Fam(B, "weekday_num|day_index|weekday_of", "i64 i64 i64", "i64",
        "Return the weekday of the valid Gregorian date y-m-d (y >= 1583) as 0 for Sunday through 6 for Saturday.", """
I64 FN(I64 y, I64 m, I64 d) {
    I64 yy = y;
    I64 mm = m;
    if (mm < 3) {
        mm += 12;
        yy -= 1;
    }
    I64 k = yy % 100;
    I64 j = yy / 100;
    I64 h = (d + 13 * (mm + 1) / 5 + k + k / 4 + j / 4 + 5 * j) % 7;
    return (h + 6) % 7;
}""", o_weekday, date),
    Fam(B, "middle_of_three|median3|mid_value", "i64 i64 i64", "i64",
        "Return the median of a, b and c.", """
I64 FN(I64 a, I64 b, I64 c) {
    if ((a <= b && b <= c) || (c <= b && b <= a)) { return b; }
    if ((b <= a && a <= c) || (c <= a && a <= b)) { return a; }
    return c;
}""", lambda a, b, c: sorted((a, b, c))[1], lambda r: tuple(ival(r, -5, 5) for _ in range(3))),
    Fam(B, "triangular|tri_number|sum_to_n", "i64", "i64",
        "Return 1 + 2 + ... + n for 0 <= n <= 3000000000.", """
I64 FN(I64 n) {
    if (n % 2 == 0) { return n / 2 * (n + 1); }
    return (n + 1) / 2 * n;
}""", lambda n: n * (n + 1) // 2, lambda r: (r.choice([0, 1, 2, 3000000000, 2999999999]) if r.random() < 0.3 else r.randint(0, 3 * 10 ** 9),)),
    Fam(B, "byte_distance|byte_hamming|mismatch_count", "u8[] u8[]", "i64",
        "Return how many positions differ between a and b, or -1 when their lengths differ.", """
I64 FN(in U8[_] a, in U8[_] b) {
    if (len(a) != len(b)) { return -1; }
    I64 n = 0;
    for i in 0..len(a) {
        if (a[i] != b[i]) { n += 1; }
    }
    return n;
}""", lambda a, b: -1 if len(a) != len(b) else sum(x != y for x, y in zip(a, b)),
        lambda r: (lambda a: (a, "".join(c if r.random() < 0.7 else "b" for c in a) if r.random() < 0.7 else text(r, "ab", 4)))(text(r, "ab", 5))),
]


# ---- programs ----
def lit_text(s):
    assert all(c in ASCII + "~|" for c in s), s
    return s


def harness(fam, fn, vectors):
    """main: each vector's arrays, the call into a local, the print"""
    lines = ["void main() {"]
    for t, args in enumerate(vectors):
        call = []
        for j, (k, a) in enumerate(zip(fam.kinds, args)):
            v = f"a{t}_{j}"
            if k in ("i64[]", "i32[]"):
                ty = "I64" if k == "i64[]" else "I32"
                lines.append(f"    {ty}[{len(a)}] {v}" + (f" = [{', '.join(map(str, a))}];" if a else ";"))
                call.append(v)
            elif k == "u8[]":
                lines.append(f"    U8[{len(a)}] {v}" + (f' = b"{lit_text(a)}";' if a else ";"))
                call.append(v)
            else:
                call.append(str(a))
        ty = "Bool" if fam.res == "bool" else "I64"
        lines.append(f"    {ty} r{t} = {fn}({', '.join(call)});")
        lines.append(f'    "{{r{t}}}\\n";')
    lines.append("}")
    return "\n".join(lines) + "\n"


def expect(fam, vectors):
    out = []
    for args in vectors:
        v = fam.oracle(*args)
        out.append(("true" if v else "false") if fam.res == "bool" else str(v))
    return out


def vectors_for(fam, seed, n=14):
    r = random.Random(seed)
    seen, out = set(), []
    for _ in range(n * 6):
        a = fam.gen(r)
        k = repr(a)
        if k in seen: continue
        try:
            v = fam.oracle(*a)
        except Exception:
            continue
        if fam.res == "i64" and not -I64MAX <= v <= I64MAX: continue
        seen.add(k); out.append(a)
        if len(out) == n: break
    return out


def run(build, src, work):
    """compile with cintc and run on the interpreter: {"compile": diag} | {"fault": ..., "out": lines} | {"out": lines}"""
    os.makedirs(work, exist_ok=True)
    for x in os.listdir(work): shutil.rmtree(os.path.join(work, x), ignore_errors=True) if os.path.isdir(os.path.join(work, x)) else os.remove(os.path.join(work, x))
    with open(os.path.join(work, "task.ci"), "w") as f: f.write(src)
    p = subprocess.run([build["cint"], "--json", "emit-c", "--root", work, "--out", os.path.join(work, "o"), "task.ci"],
                       capture_output=True, text=True, cwd=work, timeout=60)
    if p.returncode == 2:
        diags = [json.loads(l) for l in p.stderr.splitlines() if l.startswith("{")]
        d = diags[0] if diags else {"code": "?", "message": p.stderr[-200:]}
        return {"compile": {k: d.get(k) for k in ("code", "line", "column", "message")}}
    if p.returncode != 0: return {"tool": f"emit-c exit {p.returncode}: {p.stderr[-200:]}"}
    try:
        q = subprocess.run([build["interp"], "run", os.path.join(work, "o.stage-0")], capture_output=True, text=True, cwd=work, timeout=3)
    except subprocess.TimeoutExpired:
        return {"tool": "no end within 3 s"}      # a loop that does not end: such a mutant is dropped
    out = q.stdout.splitlines()
    if q.returncode == 1:
        m = re.search(r"fault\[(\w+)\]: (\S+) at task\.ci:(\d+):(\d+)", q.stderr)
        return {"fault": dict(code=m.group(1), op=m.group(2), line=int(m.group(3)), column=int(m.group(4))) if m else q.stderr[-200:], "out": out}
    if q.returncode != 0: return {"tool": f"interp exit {q.returncode}: {q.stderr[-200:]}"}
    return {"out": out}


# ---- mutants: regex sites on the function's text ----
OPS = [
    ("range_inclusive", r"0\.\.len\((\w+)\)", r"0..=len(\1)"),
    ("range_start", r"\b1\.\.len\((\w+)\)", r"0..len(\1)"),
    ("cmp_boundary", r" < ", " <= "), ("cmp_boundary", r" <= ", " < "), ("cmp_boundary", r" > ", " >= "), ("cmp_boundary", r" >= ", " > "),
    ("widening_dropped", r"\(?(\w+\[\w+\]) as I64\)?", r"\1"),
    ("widening_dropped", r"\((\w+\[\w+\]) as U32\)", r"\1"),
    ("accumulator_narrowed", r"\bI64 (\w+) = 0;", r"I32 \1 = 0;"),
    ("initializer_dropped", r"\b(I64|U8|U32|Bool) (\w+) = [^;\n]+;", r"\1 \2;"),
    ("guard_dropped", r"\n[ ]*if \([^\n]*\) \{ return [^\n;]*; \}", ""),
    ("chained_comparison", r"\((\w+) <= (\w+(?:\[\w+\])?) && \2 <= (\w+)\)", r"(\1 <= \2 <= \3)"),
    ("parentheses_dropped", r"\((\w[^()\n]*&&[^()\n]*)\) \|\|", r"\1 ||"),
    ("floor_for_trunc", r"div_trunc\(([^,]+), ([^)]+)\)", r"\1 / \2"),
    ("braces_dropped", r"(if \([^\n]*\)) \{ ([^{}\n]*;) \}", r"\1 \2"),
    ("condition_not_bool", r"while \((\w+) != 0\)", r"while (\1)"),
    ("wrap_made_checked", r" \+% ", " + "), ("wrap_made_checked", r" \*% ", " * "),
    ("off_by_one", r"len\((\w+)\) - 1", r"len(\1)"),
    ("division_order", r"(\w+) / (\w+) \* (\w+)", r"\1 * \3 / \2"),
]


def mutants(code, kinds):
    out, seen = [], {code}
    for op, pat, rep in OPS:
        for m in re.finditer(pat, code):
            s = code[:m.start()] + m.expand(rep) + code[m.end():]
            if s not in seen: seen.add(s); out.append((op, s))
    # a local named like a built-in (C3001)
    for m in re.finditer(r"\bI64 (\w+) = ", code):
        name = m.group(1)
        if name not in ("count", "sum") and "count" not in code:
            s = re.sub(rf"\b{name}\b", "count", code)
            if s not in seen: seen.add(s); out.append(("builtin_name", s))
            break
    # a parameter written in place of its local copy (C2060)
    params = re.findall(r"\b(?:I64|U8) (\w+)(?=[,)])", code.split("{")[0])
    for m in re.finditer(r"\n[ ]*I64 (\w+) = (\w+);", code):
        loc, par = m.groups()
        if par in params:
            s = code[:m.start()] + code[m.end():]
            s = re.sub(rf"\b{loc}\b", par, s)
            if s not in seen: seen.add(s); out.append(("parameter_written", s))
    return out


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()[:8], "little")


def signature(code, fn):
    return code.replace("FN", fn).split("{")[0].strip()


LEADS = ["Write a cint function `{sig}`. {desc}", "In cint, implement `{sig}`: {desc}", "{desc}\ncint signature: `{sig}`",
         "Task (cint 0.3.3): {desc} The function is `{sig}`."]


def witness_of(res, ref_out, vectors):
    if "compile" in res:
        return dict(kind="compile", **res["compile"])
    got = res["out"]
    k = next((i for i, (a, b) in enumerate(zip(got, ref_out)) if a != b), len(got))
    w = dict(vector=repr(list(vectors[k])) if k < len(vectors) else None, expected=ref_out[k] if k < len(ref_out) else None)
    if "fault" in res: return dict(kind="fault", fault=res["fault"], **w)
    return dict(kind="wrong", got=got[k] if k < len(got) else None, **w)


def family_items(fam, build, seed, variants, work):
    """train: synthesis and repair trajectories per variant; bench: synthesis tasks with their harness"""
    out, broken = [], []
    for k in range(variants):
        fn = fam.names[k % len(fam.names)]
        sig = signature(fam.code, fn)
        spec = LEADS[k % len(LEADS)].format(sig=sig, desc=fam.desc)
        vec = vectors_for(fam, seed_of(seed, fam.name, k))
        h = harness(fam, fn, vec)
        exp = expect(fam, vec)
        ref = fam.code.replace("FN", fn)
        wd = os.path.join(work, f"{fam.name}.{k}")
        r = run(build, ref + "\n\n" + h, wd)
        if r.get("out") != exp or "fault" in r:
            broken.append(dict(variant=k, result=r, expected=exp)); continue
        osha = hashlib.sha256("\n".join(exp).encode()).hexdigest()
        if fam.split == B:
            out.append(dict(id=f"cint/bench/{fam.name}/{k}", split="bench", lang="cint", family=fam.name, kind="synth",
                            prompt=spec, signature=sig, fn=fn, harness=h, expected_output=exp, reference=ref))
            continue
        out.append(dict(id=f"cint/train/{fam.name}/synth.{k}", split="train", lang="cint", family=fam.name, kind="synth",
                        spec=spec, signature=sig, solution=ref, verify=dict(vectors=len(vec), output_sha256=osha)))
        for mi, (op, m) in enumerate(mutants(fam.code, fam.kinds)):
            cand = m.replace("FN", fn)
            r2 = run(build, cand + "\n\n" + h, wd)
            if "tool" in r2 or (r2.get("out") == exp and "fault" not in r2): continue      # equivalent or endless: dropped
            out.append(dict(id=f"cint/train/{fam.name}/{mi:02d}.{k}", split="train", lang="cint", family=fam.name,
                            kind="repair", op=op, spec=spec, signature=sig, candidate=cand, witness=witness_of(r2, exp, vec),
                            repair=ref, verify=dict(vectors=len(vec), output_sha256=osha)))
    return out, broken


def load_build(b):
    j = json.load(open(os.path.join(b, "build.json")))
    j["cint"], j["interp"] = os.path.join(b, "boot", "gcc", "cint"), os.path.join(b, "interp", "cint-interp")
    return j


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def gen(out, bdir, index, seed, jobs, variants):
    sys.path.insert(0, HERE)
    import pod_scrub
    ix = pod_scrub.Index(index)
    build = load_build(bdir)
    os.makedirs(out, exist_ok=True)
    work = tempfile.mkdtemp(prefix="podcint-")
    train = [f for f in FAMS if f.split == T]
    bench = [f for f in FAMS if f.split == B]
    assert not {f.name for f in train} & {f.name for f in bench}
    try:
        with ThreadPoolExecutor(jobs) as ex:
            tr = list(ex.map(lambda f: family_items(f, build, seed, variants, os.path.join(work, "t")), train))
            bn = list(ex.map(lambda f: family_items(f, build, seed, BENCH_VARIANTS, os.path.join(work, "b")), bench))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    broken = {f.name: b for f, (_, b) in zip(train + bench, tr + bn) if b}
    made = [t for ts, _ in tr for t in ts]
    rows, refused = [], {}
    for t in made:
        if ix.screen(t): refused[t["family"]] = refused.get(t["family"], 0) + 1
        else: rows.append(t)
    # each bench family gives its first BENCH_PER clean variants; a family short of that leaves the bench short of 64
    brows, bhit = [], []
    for ts, _ in bn:
        clean = []
        for t in ts:
            if ix.screen(t): bhit.append(t["id"])
            elif len(clean) < BENCH_PER: clean.append(t)
        brows += clean
    files = {"cint-train.jsonl": rows, "cint-bench-64.jsonl": brows}
    for n, rs in files.items(): write_jsonl(os.path.join(out, n), rs)
    kinds = {}
    for t in rows:
        key = t["kind"] if t["kind"] == "synth" else f"repair/{t['witness']['kind']}"
        kinds[key] = kinds.get(key, 0) + 1
    codes = {}
    for t in rows:
        if t["kind"] == "repair":
            w = t["witness"]
            c = w.get("code") or (w["fault"]["code"] if isinstance(w.get("fault"), dict) else None) or "wrong_output"
            codes[c] = codes.get(c, 0) + 1
    rep = dict(schema="datum-pod-cintgen-1", seed=seed, variants=variants, index=ix.head["index_sha256"],
               build={k: build[k] for k in ("cint_version", "tool_version", "tree")},
               train_families=len(train), bench_families=len(bench), generated=dict(train=len(made), bench=sum(len(ts) for ts, _ in bn)),
               refused_by_screen=dict(train=refused, bench=bhit), counts={n: len(rs) for n, rs in files.items()},
               train_kinds=dict(sorted(kinds.items())), witness_codes=dict(sorted(codes.items())),
               references_failing=sorted(broken), files={n: sha_file(os.path.join(out, n)) for n in files})
    with open(os.path.join(out, "cint-gen.json"), "w") as f: json.dump(rep, f, indent=1, sort_keys=True); f.write("\n")
    print(json.dumps(rep["counts"]), json.dumps(rep["train_kinds"]), "broken:", {k: v[0]["result"] for k, v in broken.items()} or "none")
    ok = not broken and len(rows) >= 1000 and len(brows) == 64 and not any(ix.screen(t) for t in brows)
    if not ok: print("refused: fewer than 1,000 train trajectories, a bench size other than 64, a bench hit, or a broken reference")
    return 0 if ok else 1


def build_cint(tree, out):
    out = os.path.abspath(out)
    env = dict(os.environ, CINT_BUILD=out)
    r = subprocess.run([sys.executable, os.path.join(tree, "tools", "cint_bootstrap.py"), "--leg", "gcc"], env=env, cwd=tree)
    if r.returncode: return r.returncode
    os.makedirs(os.path.join(out, "interp"), exist_ok=True)
    src = [os.path.join(tree, p) for p in ("interp/sir_read.c", "interp/sir_exec.c", "interp/cint_interp_main.c", "rt/cint_rt.c",
                                           "rt/cint_state.c", "rt/cint_rec.c")]
    r = subprocess.run(["gcc", "-std=c17", "-O2", "-DCINT_RT_HELPERS_PORTABLE", "-fPIC", "-I" + os.path.join(tree, "rt"), *src,
                        "-o", os.path.join(out, "interp", "cint-interp"), "-ldl"])
    if r.returncode: return r.returncode
    ver = subprocess.run([os.path.join(out, "boot", "gcc", "cint"), "--version"], capture_output=True, text=True).stdout.strip()
    tv = re.search(r'TOOL_VERSION "([^"]+)"', open(os.path.join(tree, "cli", "cint_receipt.h")).read())
    j = dict(cint_version=ver, tool_version=tv.group(1) if tv else None, tree=os.environ.get("CINT_COMMIT") or tree)
    with open(os.path.join(out, "build.json"), "w") as f: json.dump(j, f, indent=1, sort_keys=True); f.write("\n")
    print(json.dumps(j))
    return 0


def grade_tasks(tasks, answers, bdir):
    """{task id: passed} of answers (the last fenced block, or the whole text) run with each task's harness"""
    build = load_build(bdir)
    work = tempfile.mkdtemp(prefix="podcint-grade-")
    out = {}
    try:
        for t in tasks:
            a = answers.get(t["id"])
            code = re.findall(r"```(?:cint|ci|c)?\n(.*?)```", a, re.S)[-1] if a and "```" in a else a
            ok = False
            if code:
                r = run(build, code.strip() + "\n\n" + t["harness"], os.path.join(work, "g"))
                ok = r.get("out") == t["expected_output"] and "fault" not in r
            out[t["id"]] = ok
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build"); a.add_argument("tree"); a.add_argument("out")
    a = sub.add_parser("gen"); a.add_argument("out"); a.add_argument("--build", required=True); a.add_argument("--index", required=True)
    a.add_argument("--seed", type=int, default=20261218); a.add_argument("--jobs", type=int, default=4); a.add_argument("--variants", type=int, default=8)
    a = sub.add_parser("grade"); a.add_argument("tasks"); a.add_argument("answers"); a.add_argument("--build", required=True)
    a = ap.parse_args()
    if a.cmd == "build": return build_cint(a.tree, a.out)
    if a.cmd == "gen": return gen(a.out, a.build, a.index, a.seed, a.jobs, a.variants)
    if a.cmd == "grade":
        tasks = [json.loads(l) for l in open(a.tasks) if l.strip()]
        ans = {r["id"]: r["output"] for r in (json.loads(l) for l in open(a.answers) if l.strip())}
        for k, v in grade_tasks(tasks, ans, a.build).items(): print(json.dumps(dict(id=k, passed=v)))
        return 0


if __name__ == "__main__":
    sys.exit(main())
