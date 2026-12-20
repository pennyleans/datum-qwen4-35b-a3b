/* One 32-element run of the edition 2 coded matrix types, L-5.
 * Offsets into the weights and quantized bytes are measured in bytes.
 * The scale array starts at offsetD words. */
uint u8at(uint pos) { return (weights[pos / 4u] >> (8*(pos & 3u))) & 255u; }
uint u16at(uint pos) { return u8at(pos) | (u8at(pos+1) << 8); }

uint binary16(uint h) {
    uint s = (h & 32768u) << 16;
    uint v = h & 32767u;
    if (v < 1024u) return s | mul32(floatBitsToUint(float(v)), 0x33800000u);
    if (v >= 31744u) return s | 0x7f800000u | ((v & 1023u) << 13);
    return s | ((v << 13) + (112u << 23));
}

uint plainTerm(uint row, uint k, uint acc) {
    uint col = row*n+k;
    uint w = op == 0u ? weights[col] :
             op == 30u ? u16at(2*col) << 16 : binary16(u16at(2*col));
    return fma32(w, x[offsetQ+k], acc);
}

uint codedTerm(uint row, uint k, uint acc) {
    const int iq[16] = int[16](-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113);
    uint stride = op == 8u ? 34u : op == 12u ? 144u : op == 13u ? 176u : op == 14u ? 210u : 136u;
    uint base = stride * (op == 8u ? row * (n/32u) + k : row * (n/256u) + k/8u);
    uint j = k % 8u;
    uint q = offsetQ + 32*k;
    uint dw = binary16(u16at(base + (op == 14u ? 208u : 0u)));
    int s = 0, m = 0;
    if (op == 8u) {
        for (uint i = 0; i < 32; i++) s += byteAt(base+2+i)*codeAt(q+i);
    } else if (op == 23u) {
        uint lo = (u8at(base+4+j/2) >> (4u*(j%2))) & 15u;
        uint hi = (u16at(base+2) >> (2*j)) & 3u;
        for (uint i = 0; i < 16; i++) {
            uint v = u8at(base+8+j*16+i);
            s += iq[v & 15u]*codeAt(q+i) + iq[v >> 4]*codeAt(q+16+i);
        }
        s *= int(lo | (hi << 4))-32;
    } else if (op == 14u) {
        uint halfId = j / 4u, group = j % 4u;
        int sc0 = byteAt(base+192+2*j), sc1 = byteAt(base+193+2*j);
        for (uint i = 0; i < 32; i++) {
            uint lo = (u8at(base+64*halfId+32*(group%2)+i) >> (4*(group/2))) & 15u;
            uint hi = (u8at(base+128+32*halfId+i) >> (2*group)) & 3u;
            int w = int(lo | (hi << 4)) - 32;
            s += (i < 16 ? sc0 : sc1)*w*codeAt(q+i);
        }
    } else {
        uint a = base+4;
        uint sc = j < 4 ? u8at(a+j) & 63u :
            (u8at(a+j+4) & 15u) | ((u8at(a+j-4) >> 6) << 4);
        uint mn = j < 4 ? u8at(a+j+4) & 63u :
            (u8at(a+j+4) >> 4) | ((u8at(a+j) >> 6) << 4);
        uint low = base + (op == 13u ? 48u : 16u) + 32*(j/2);
        int sumQ = 0;
        for (uint i = 0; i < 32; i++) {
            uint w = (u8at(low+i) >> (4*(j%2))) & 15u;
            if (op == 13u) w |= ((u8at(base+16+i) >> j) & 1u) << 4;
            int qi = codeAt(q+i);
            s += int(w)*qi;
            sumQ += qi;
        }
        s *= int(sc);
        m = int(mn)*sumQ;
    }
    uint dx = x[offsetD+k];
    acc = fma32(floatBitsToUint(float(s)), mul32(dw, dx), acc);
    if (op == 12u || op == 13u)
        acc = fma32(floatBitsToUint(float(m)) ^ signBit, mul32(binary16(u16at(base+2)), dx), acc);
    return acc;
}
