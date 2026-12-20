#include "read_v.cuh"

// Synthetic Q4 cache and score rows. No model files needed.
static __device__ unsigned sample_bits(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

static __global__ void fill_cache(Block4 *blocks, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Block4 &b = blocks[i];
    unsigned u = sample_bits(i + 51);
    b.s = __float2half_rn((1 + (u & 1023)) * 0x1p-11f);
    b.o = __float2half_rn(-float((u >> 10) & 1023) * 0x1p-6f);
    for (int j = 0; j < 16; ++j)
        b.bytes[j] = u8(sample_bits(16*i + j + 13));
}

static __global__ void fill_scores(float *scores, int start, int stride) {
    const int r = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= stride) return;
    const int i = r * stride + j;
    const unsigned u = sample_bits(i + 91);
    // Poison the causally masked tail so reading a future position fails.
    scores[i] = j > start + r / 32 ? __uint_as_float(0x7fc00001u)
              : (u % 29 == 1 ? -130.f : (int(u & 65535) - 32768) * 0x1p-12f);
}

static void compare(Cache cache, int length, int tokens, int padding, int repeats) {
    Pool pool;
    const int rows = tokens * 32, stride = length + padding, start = length - tokens;
    const int count = rows * D;
    float *scores = pool.make<float>(size_t(rows) * stride);
    float *out = pool.make<float>(count + 32);
    int error = 0;
    int *err = pool.make<int>(1, &error);
    fill_scores<<<dim3((stride+255)/256, rows),256>>>(scores, start, stride);
    normalize_scores<<<rows,256>>>(scores, start, stride, false, err);
    CU(cudaGetLastError());
    CU(cudaMemcpy(&error, err, sizeof(error), cudaMemcpyDeviceToHost));
    need(!error, "normalization failed");
    auto run = [&](bool fast) {
        if (fast) fast_values(out, scores, cache, start, stride, rows);
        else attention_values<<<rows,256>>>(out, scores, cache, start, stride);
    };
    auto capture = [&](bool fast) {
        CU(cudaMemset(out, 0xff, sizeof(float)*(count+32)));
        run(fast);
        CU(cudaGetLastError());
        vector<u32> data(count + 32);
        CU(cudaMemcpy(data.data(), out, data.size()*sizeof(u32), cudaMemcpyDeviceToHost));
        for (int i=count; i<count+32; ++i) need(data[i] == 0xffffffffu, "overwrote tail");
        data.resize(count);
        return data;
    };
    auto ref = capture(false), opt = capture(true);
    for (int i=0; i<count; ++i) {
        if (ref[i] != opt[i] || (ref[i] & 0x7f800000u) == 0x7f800000u) {
            cerr << "length=" << length << " tokens=" << tokens << " stride=" << stride
                 << " token=" << i/Q << " head=" << (i/D)%32 << " col=" << i%D
                 << " reference=0x" << hex << ref[i] << " fast=0x" << opt[i] << dec << endl;
            throw runtime_error("nonfinite or different output");
        }
    }
    cout << "PASS length=" << length << " tokens=" << tokens << " stride=" << stride
         << " sha256=" << sha(ref.data(), count*sizeof(u32));
    if (repeats > 0) {
        cudaEvent_t begin, end;
        CU(cudaEventCreate(&begin));
        CU(cudaEventCreate(&end));
        double us[2] = {};
        for (bool fast : {false,true,true,false}) {
            run(fast);
            CU(cudaEventRecord(begin));
            for (int i=0; i<repeats; ++i) run(fast);
            CU(cudaGetLastError());
            CU(cudaEventRecord(end));
            CU(cudaEventSynchronize(end));
            float ms;
            CU(cudaEventElapsedTime(&ms, begin, end));
            us[fast] += 500.0 * ms / repeats;
        }
        CU(cudaEventDestroy(begin));
        CU(cudaEventDestroy(end));
        cout << fixed << setprecision(3) << " ref_us=" << us[0] << " fast_us=" << us[1]
             << " speedup=" << us[0]/us[1];
    }
    cout << endl;
}

int main(int argc, char **argv) try {
    need(argc<=2, "read_v_test [repeats, 0 for correctness only]");
    const int repeats = argc==2 ? stoi(argv[1]) : 3;
    need(repeats>=0 && repeats<=1000, "expected repeats in 0..1000");
    cudaDeviceProp props{};
    CU(cudaGetDeviceProperties(&props,0));
    cout << props.name << " sm_" << props.major << props.minor << " repeats=" << repeats << endl;
    Pool pool;
    constexpr int slots = 131072;
    Cache cache{nullptr, pool.make<Block4>(slots*16), slots};
    fill_cache<<<(slots*16)/256,256>>>(cache.global, slots*16);
    CU(cudaGetLastError());
    for (int tokens=1; tokens<=8; ++tokens) {
        compare(cache, tokens, tokens, 5, 0);
        compare(cache, 1024+tokens, tokens, 19, 0);
    }
    for (int n : {1024,4096,16384,32768,65536,98304,131072})
        for (int tokens : {1,4,8}) compare(cache, n, tokens, 0, repeats);
    return 0;
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
}
