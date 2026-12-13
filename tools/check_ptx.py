#!/usr/bin/env python3
"""Law check on PTX text: every floating-point instruction is on the allowed list.
Arithmetic must carry an explicit .rn (the driver may fuse or reorder unqualified mul/add);
no binary64, no approximate or special-function instruction.
usage: check_ptx.py FILE.ptx"""
import re, sys, collections

ALLOWED = {
    "fma.rn.f32", "mul.rn.f32", "add.rn.f32", "sub.rn.f32", "div.rn.f32", "sqrt.rn.f32",
    "rcp.rn.f32",   # what the backend emits for 1.0f / x; correctly rounded like div.rn
    "cvt.rn.f32.s32", "cvt.rn.f32.u32", "cvt.rn.f32.s16", "cvt.rn.f32.u16", "cvt.rn.f32.s64", "cvt.rn.f32.u64",
    "cvt.rzi.s32.f32",
    "abs.f32", "neg.f32", "mov.f32", "selp.f32",
    "setp.gt.f32", "setp.lt.f32", "setp.ge.f32", "setp.le.f32", "setp.eq.f32", "setp.neu.f32",
    "setp.nan.f32", "setp.num.f32", "setp.gtu.f32", "setp.ltu.f32", "setp.geu.f32", "setp.leu.f32", "setp.ne.f32",
    "ld.v4.f32", "ld.global.v4.f32",   # a 16-byte read of four binary32
    "ld.global.f32", "st.global.f32", "ld.param.f32", "ld.f32", "st.f32", "ld.local.f32", "st.local.f32",
    "ld.shared.f32", "st.shared.f32",  # a warp's partial sums through shared memory (trees32): moves, no arithmetic
}
seen = collections.Counter()
bad = []
for n, line in enumerate(open(sys.argv[1], encoding="ascii"), 1):
    code = line.split("//")[0].strip()
    code = re.sub(r"^@!?%p\d+\s+", "", code)
    m = re.match(r"([a-z][a-z0-9_.]*)\s", code)
    if not m or code.startswith("."):
        continue
    op = m.group(1)
    if re.search(r"\.f(16|32|64)\b", op):
        seen[op] += 1
        if op not in ALLOWED:
            bad.append((n, code))
for op in sorted(seen):
    print(f"{seen[op]:6d}  {op}")
for n, code in bad:
    print(f"REFUSED line {n}: {code}")
print("PASS: every float instruction is on the list" if not bad else f"FAIL: {len(bad)} instructions off the list")
sys.exit(1 if bad else 0)
