/* LAW L-1 and L-3. We keep the native operation for normal inputs and
 * results. A device without DenormPreserve can flush either boundary,
 * so we recompute those cases with integer arithmetic on the device. */
const uint signBit = 0x80000000u;
const uint normalMin = 0x00800000u;
const uint magnitude = 0x7fffffffu;

uint significand(uint u, out int e) {
    int field = int((u >> 23) & 255u);
    uint m = u & 0x7fffffu;
    e = field - 127;
    if (field != 0) return m | normalMin;
    if (m == 0u) return 0u;
    int d = 23 - findMSB(m);
    e = -126 - d;
    return m << d;
}

/* a*b+c, one rounding. The leading bit of each aligned finite operand
 * starts at 60. The 48-bit product is exact until alignment. When bits
 * fall off the right, cancellation can no longer expose them. */
uint exactFma(uint a, uint b, uint c) {
    /* A subnormal can trigger this path beside a nonfinite operand.
     * Resolve the exceptional cases before extracting significands. */
    const uint inf = 0x7f800000u, nan = 0x7fc00000u;
    uint ax = a & magnitude, bx = b & magnitude, cx = c & magnitude;
    if (max(ax, max(bx, cx)) >= inf) {
        if (ax > inf || bx > inf || cx > inf) return nan;
        if (ax == inf || bx == inf) {
            uint product = ((a ^ b) & signBit) | inf;
            if (ax == 0u || bx == 0u || (cx == inf && c != product)) return nan;
            return product;
        }
        return c;
    }
    int ea, eb, ec;
    uint ma = significand(a, ea), mb = significand(b, eb), mc = significand(c, ec);
    uint sp = (a ^ b) & signBit, sc = c & signBit;
    if (ma == 0u || mb == 0u) return mc == 0u ? (sp & sc) : c;
    uint64_t p = uint64_t(ma) * mb;
    int hi = int(p >> 47);
    p <<= 14 - hi;
    int e = ea + eb + hi;
    uint64_t r = uint64_t(mc) << 37;
    if (mc != 0u) {
        if (ec > e || (ec == e && r > p)) {
            uint64_t tmp = p; p = r; r = tmp;
            int te = e; e = ec; ec = te;
            uint ts = sp; sp = sc; sc = ts;
        }
        int d = min(e - ec, 63);
        uint64_t t = r >> d;
        t |= uint((t << d) != r);
        p = sp == sc ? p + t : p - t;
    }
    if (p == 0ul) return 0u;
    int top = (p >> 32) != 0ul ? 32 + findMSB(uint(p >> 32)) : findMSB(uint(p));
    e += top - 60;
    if (e > 127) return sp | 0x7f800000u;
    int shift = top - 23 + max(-126 - e, 0);
    if (shift >= 64) return sp;
    uint mant;
    if (shift > 0) {
        mant = uint(p >> shift);
        uint64_t lost = p - (uint64_t(mant) << shift);
        uint64_t mid = 1ul << (shift - 1);
        mant += uint(lost > mid || (lost == mid && (mant & 1u) != 0u));
    } else {
        mant = uint(p << (-shift));
    }
    return sp | ((uint(max(e, -126) + 126) << 23) + mant);
}

bool tiny(uint u) { return (u & magnitude) - 1u < normalMin - 1u; }

uint add32(uint a, uint b) {
    precise float f = uintBitsToFloat(a) + uintBitsToFloat(b);
    uint v = floatBitsToUint(f);
#ifndef NATIVE_PROBE
    if (tiny(a) || tiny(b) || (v & magnitude) < normalMin)
        return exactFma(a, 0x3f800000u, b);
#endif
    return v;
}

uint mul32(uint a, uint b) {
    precise float f = uintBitsToFloat(a) * uintBitsToFloat(b);
    uint v = floatBitsToUint(f);
#ifndef NATIVE_PROBE
    if (tiny(a) || tiny(b) || (v & magnitude) < normalMin)
        return exactFma(a, b, (a ^ b) & signBit);
#endif
    return v;
}

uint fma32(uint a, uint b, uint c) {
    float f = fma(uintBitsToFloat(a), uintBitsToFloat(b), uintBitsToFloat(c));
    uint v = floatBitsToUint(f);
#ifndef NATIVE_PROBE
    if (tiny(a) || tiny(b) || tiny(c) || (v & magnitude) < normalMin)
        return exactFma(a, b, c);
#endif
    return v;
}
