// CPU differential check of shared arithmetic. The optional CUDA binary calls the real launcher.
#include "ggml.h"
#include "gguf.h"
#include "datum-gt-core.cuh"
#ifdef TEST_DEVICE
#include "datum-gt.cuh"
#endif

extern "C" {
#include "df.h"
}

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

using namespace datum_gt;
static std::mt19937 rng(497);
static size_t results;
static constexpr int banks = 3, top = 2, tokens = 3;
static const int32_t picks[top*tokens] = {2, 0, 1, 2, 0, 1};

#ifdef TEST_DEVICE
static void checked(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

static void device(ggml_tensor * out, float * got) {
    cudaStream_t stream;
    checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int i = 0; i < 3; ++i) {
        auto * t = out->src[i];
        void * src = t->data;
        checked(cudaMalloc(&t->data, ggml_nbytes(t)));
        checked(cudaMemcpyAsync(t->data, src, ggml_nbytes(t), cudaMemcpyHostToDevice, stream));
    }
    checked(cudaMalloc(&out->data, ggml_nbytes(out)));
    ggml_cuda_gt_experts(out, stream);
    checked(cudaGetLastError());
    checked(cudaMemcpyAsync(got, out->data, ggml_nbytes(out), cudaMemcpyDeviceToHost, stream));
    checked(cudaStreamSynchronize(stream));
    for (int i = 0; i < 3; ++i) {
        checked(cudaFree(out->src[i]->data));
    }
    checked(cudaFree(out->data));
    checked(cudaStreamDestroy(stream));
}
#endif

static void check(ggml_type type, int n, int rows, int vectors, bool rotate, std::vector<uint8_t> & data) {
    const bool two = type == GGML_TYPE_DF_GT2_XS;
    const size_t stride = ggml_row_size(type, n);
    const int wire = two ? 1002 : 1001;
    GGML_ASSERT(data.size() == stride*rows*banks);
    GGML_ASSERT(ggml_validate_row_data(type, data.data(), data.size()));
    auto * ctx = ggml_init({65536, nullptr, true});
    auto * w = ggml_new_tensor_3d(ctx, type, n, rows, banks);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, vectors, tokens);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top, tokens);
    auto * dst = ggml_mul_mat_id(ctx, w, x, ids);
    GGML_ASSERT(supports(dst));
    dst->src[3] = x;
    GGML_ASSERT(!supports(dst));
    dst->src[3] = nullptr;
    w->nb[1]++;
    GGML_ASSERT(!supports(dst));
    w->nb[1]--;
    x->type = GGML_TYPE_BF16;
    GGML_ASSERT(!supports(dst));
    x->type = GGML_TYPE_F32;
    GGML_ASSERT(supports(dst));

    std::vector<float> raw(n*vectors*tokens);
    for (float & z : raw) {
        z = (int(rng()%2001)-1000)/333.0f;
    }
    std::fill_n(raw.data(), 64, 0x1p-149f);
    std::fill_n(raw.data()+64, 64, 0x1p-100f);
    for (int i = 128; i < 160; ++i) {
        raw[i] = i == 159 ? 127.0f : i-144.5f;
    }
    auto input = raw;
    if (rotate) {
        df_fwht64_f32(input.data(), raw.data(), int(raw.size()));
    }
    int32_t routes[top*tokens];
    std::copy_n(picks, top*tokens, routes);
    w->data = data.data();
    x->data = input.data();
    ids->data = routes;

    std::vector<float> expected(top*tokens*rows), got(expected.size());
    std::vector<run> runs(n/32);
    std::vector<int8_t> q(n);
    std::vector<float> dx(n/32);
    std::vector<int32_t> sums(n/32);
    df_act32 a = {n, q.data(), dx.data(), sums.data()};
    for (int i = 0; i < tokens*top; ++i) {
        const float * v = input.data() + (i/top*vectors + i%vectors)*n;
        const uint8_t * bank = data.data() + picks[i]*rows*stride;
        df_act32_quant(v, &a);
        df_int_matvec(wire, bank, n, rows, &a, &expected[i*rows]);
        for (int k = 0; k < n/32; ++k) {
            quantize(v+32*k, runs[k]);
            GGML_ASSERT(memcmp(runs[k].q, q.data()+32*k, 32) == 0 && runs[k].d == dx[k]);
        }
        for (int j = 0; j < rows; ++j) {
            const uint8_t * b = bank + j*stride;
            float p[32];
            for (int l = 0; l < 32; ++l) {
                p[l] = two ? stripe<true>(b, runs.data(), n/32, l) : stripe<false>(b, runs.data(), n/32, l);
            }
            for (int step = 16; step; step /= 2) {
                for (int l = 0; l < step; ++l) {
                    p[l] += p[l+step];
                }
            }
            got[i*rows+j] = p[0];
        }
    }
    GGML_ASSERT(memcmp(expected.data(), got.data(), got.size()*sizeof(float)) == 0);
#ifdef TEST_DEVICE
    device(dst, got.data());
    GGML_ASSERT(memcmp(expected.data(), got.data(), got.size()*sizeof(float)) == 0);
#endif
    results += got.size();
    ggml_free(ctx);
}

static void synthetic() {
    float bad[32] = {};
    bad[17] = std::numeric_limits<float>::infinity();
    run a;
    quantize(bad, a);
    GGML_ASSERT(std::isnan(a.d));
    for (int t = -121; t <= 121; ++t) {
        const uint8_t byte = uint8_t(t);
        int sum = 0;
        for (int i = 4; i >= 0; --i) {
            sum = 3*sum + trit(&byte, i);
        }
        GGML_ASSERT(sum == t);
    }
    for (auto type : {GGML_TYPE_DF_GT1_XS, GGML_TYPE_DF_GT2_XS}) {
        const int bytes = int(ggml_type_size(type));
        for (int n : {512, 2048}) {
            for (int i = 0; i < 16; ++i) {
                const int rows = i%2 ? 11 : 8;
                std::vector<uint8_t> data(ggml_row_size(type, n)*rows*banks);
                for (size_t j = 0; j < data.size(); j += bytes) {
                    const uint16_t h[] = {0, 1, 0x03ff, 0x0400, 0x3555, 0x7bff};
                    const auto d = h[rng()%6];
                    data[j] = d & 255;
                    data[j+1] = d >> 8;
                    for (int k = 4; k < 12; ++k) {
                        data[j+k] = int(rng()%255)-127;
                    }
                    for (int k = 12; k < bytes; ++k) {
                        data[j+k] = (k-12)%52 == 51 ? int(rng()%3)-1 : int(rng()%243)-121;
                    }
                }
                check(type, n, rows, i&2 ? 1 : top, i&4, data);
            }
        }
    }
}

static void sample(const char * file) {
    auto * meta = gguf_init_from_file(file, {true, nullptr});
    GGML_ASSERT(meta);
    std::ifstream f(file, std::ios::binary);
    int one = 0, two = 0;
    size_t read = 0;
    for (int i = 0; i < gguf_get_n_tensors(meta); ++i) {
        const auto type = gguf_get_tensor_type(meta, i);
        if (type != GGML_TYPE_DF_GT1_XS && type != GGML_TYPE_DF_GT2_XS) {
            continue;
        }
        const auto * ne = gguf_get_tensor_ne(meta, i);
        GGML_ASSERT((ne[0] == 512 || ne[0] == 2048) && ne[1] >= 3 && ne[2] >= banks);
        const int n = int(ne[0]);
        const size_t base = gguf_get_data_offset(meta) + gguf_get_tensor_offset(meta, i);
        const size_t stride = ggml_row_size(type, n);
        std::vector<uint8_t> data(banks*3*stride);
        for (int k = 0; k < banks; ++k) {
            const size_t expert = k*(ne[2]-1)/(banks-1);
            f.seekg(base + expert*ne[1]*stride);
            f.read((char *) data.data()+k*3*stride, 3*stride);
            GGML_ASSERT(f);
        }
        read += data.size();
        check(type, n, 3, n == 512 ? top : 1, true, data);
        ++(type == GGML_TYPE_DF_GT2_XS ? two : one);
    }
    gguf_free(meta);
    GGML_ASSERT(one && two);
    printf("GT1=%d GT2=%d tensors sampled, %zu payload bytes\n", one, two, read);
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 1 || argc == 2);
    synthetic();
    printf("Synthetic scalar products matched: %zu\n", results);
    if (argc == 2) {
        sample(argv[1]);
    }
#ifdef TEST_DEVICE
    printf("Device and host products matched Datum CPU: %zu\n", results);
#else
    printf("Host arithmetic matched Datum CPU: %zu. No GPU run.\n", results);
#endif
}
