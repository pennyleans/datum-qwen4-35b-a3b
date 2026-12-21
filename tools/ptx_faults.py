"""Planted faults for the exact checks: three edits of a copy of ptx/df_fwd.ptx, in the RMS kernels
(k_rms for steps, k_rms_b for passes) that quantize each normed row to int8 for the next product.
  fastdiv: the 127 / amax reciprocal by div.full.f32 (within 2 ulp) instead of div.rn.f32 (exact)
  trunc:   the round-to-integer of the int8 codes by add.rz.f32 instead of add.rn.f32
  rsqrt:   the norm's 1 / sqrt(mean + eps) by rsqrt.approx.f32 instead of sqrt.rn.f32 then rcp.rn.f32
usage: python3 tools/ptx_faults.py SRC_DIR OUT_DIR   (SRC_DIR holds df_fwd.ptx and df_fwd80.ptx)
Writes OUT_DIR/{rsqrt,fastdiv,trunc}/df_fwd.ptx with df_fwd80.ptx copied beside each, and prints each edit."""
import hashlib, os, re, shutil, sys

src, out = sys.argv[1], sys.argv[2]
text = open(os.path.join(src, "df_fwd.ptx")).read().split("\n")

def bodies():
    """(name, first line, last line) of k_rms and k_rms_b."""
    spans, name, start = [], None, None
    for i, l in enumerate(text):
        m = re.match(r"\.visible \.entry (k_rms(?:_b)?)\(", l)
        if m: name, start = m.group(1), i
        elif name and l == "}":
            spans.append((name, start, i)); name = None
    return spans

def mutate(kind):
    t = list(text); edits = []
    for name, a, b in bodies():
        hits = []
        for i in range(a, b):
            l = t[i]
            if kind == "fastdiv":
                m = re.match(r"\s*mov\.f32\s+(%f\d+), 0f42FE0000;", l)
                if m:
                    for j in range(i + 1, min(i + 4, b)):
                        if re.match(r"\s*div\.rn\.f32\s+%f\d+, " + re.escape(m.group(1)) + r", %f\d+;", t[j]):
                            hits.append(j); break
            elif kind == "trunc" and re.match(r"\s*add\.rn\.f32\s+%f\d+, %f\d+, 0f4B400000;", l):
                hits.append(i)
            elif kind == "rsqrt":
                m = re.match(r"(\s*)sqrt\.rn\.f32\s+(%f\d+), (%f\d+);", l)
                n = re.match(r"(\s*)rcp\.rn\.f32\s+(%f\d+), (%f\d+);", t[i + 1]) if m else None
                if m and n and n.group(3) == m.group(2): hits.append(i)
        if len(hits) != 1:
            sys.exit(f"{kind}: {name} has {len(hits)} matching lines, want 1")
        j = hits[0]; old = t[j]
        if kind == "rsqrt":
            m = re.match(r"(\s*)sqrt\.rn\.f32\s+(%f\d+), (%f\d+);", old)
            n = re.match(r"(\s*)rcp\.rn\.f32\s+(%f\d+), (%f\d+);", t[j + 1])
            old = old + " / " + t[j + 1].strip()
            t[j] = f"{m.group(1)}mov.f32 \t{m.group(2)}, {m.group(3)};"
            t[j + 1] = f"{n.group(1)}rsqrt.approx.f32 \t{n.group(2)}, {m.group(3)};"
            new = t[j].strip() + " / " + t[j + 1].strip()
        else:
            t[j] = old.replace("div.rn.f32", "div.full.f32") if kind == "fastdiv" else old.replace("add.rn.f32", "add.rz.f32")
            new = t[j].strip()
        edits.append(f"{name} line {j + 1}: {old.strip()}  ->  {new}")
    d = os.path.join(out, kind); os.makedirs(d, exist_ok=True)
    body = "\n".join(t)
    open(os.path.join(d, "df_fwd.ptx"), "w").write(body)
    shutil.copy(os.path.join(src, "df_fwd80.ptx"), d)
    print(kind, hashlib.sha256(body.encode()).hexdigest())
    for e in edits: print("  " + e)

for k in ("rsqrt", "fastdiv", "trunc"): mutate(k)
