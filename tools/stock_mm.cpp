// Stock llama.cpp as a witness for picture input: binary32 logits of every cell, on the CPU, F32 cache, no flash
// attention; a text token per decode, a whole picture in one decode (one ubatch, as mtmd sends a picture that
// fits n_ubatch: stock reads the n-gram predecessors of picture cells in ubatch order, so a picture split over
// ubatches reads others). The script (one entry per line) is the layout mtmd builds for a picture:
//   t ID          a text token at the next position p: M-RoPE [p, p, p, 0]
//   p NX NY       a picture of NX x NY rows starting at p0: row i at [p0, p0 + i / NX, p0 + i % NX, 0],
//                 then the next position is p0 + max(NX, NY). The rows are synthetic: row k (counted over the
//                 whole script) has value ((k * 131 + d * 71) % 257 - 128) / 256 in column d.
// usage: stock_mm [--tap SUBSTR] --script FILE --logits OUT MODEL.gguf [MORE.gguf ...]
// --tap writes every F32 graph tensor whose name contains SUBSTR to OUT.taps: a text line
// "cell name n ne0 ne1 ne2 ne3" (cell: the decode's first cell), then n binary32.
// Build like tools/stock_ref.cpp:
//   g++ -O2 -std=c++17 -I$S/include -I$S/ggml/include stock_mm.cpp -L$B/bin -lllama -lggml -lggml-base -Wl,-rpath,$B/bin
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const char * tap_sub = nullptr;
static FILE * tapf = nullptr;
static int cur_cell = 0;
static bool cb(struct ggml_tensor * t, bool ask, void *) {
    const bool hit = tap_sub && strstr(t->name, tap_sub);
    if (ask) return hit;
    if (!hit || t->type != GGML_TYPE_F32) return true;
    size_t n = ggml_nelements(t);
    std::vector<float> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n * 4);
    fprintf(tapf, "%d %s %zu %lld %lld %lld %lld\n", cur_cell, t->name, n, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    fwrite(buf.data(), 4, n, tapf); fputc('\n', tapf);
    return true;
}

int main(int argc, char ** argv) {
    const char * script = nullptr, * out = nullptr; std::vector<const char *> paths;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--script") && i + 1 < argc) script = argv[++i];
        else if (!strcmp(argv[i], "--logits") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--tap") && i + 1 < argc) tap_sub = argv[++i];
        else paths.push_back(argv[i]);
    }
    if (!script || !out || paths.empty()) { fprintf(stderr, "usage: stock_mm --script FILE --logits OUT MODEL.gguf [MORE.gguf ...]\n"); return 2; }
    struct item { char kind; int a, b; };
    std::vector<item> items; int n_cells = 0;
    {
        FILE * f = fopen(script, "r"); char k; int a, b;
        while (f && fscanf(f, " %c %d", &k, &a) == 2) {
            if (k == 'p') { if (fscanf(f, "%d", &b) != 1) return 2; items.push_back({k, a, b}); n_cells += a * b; }
            else { items.push_back({k, a, 0}); n_cells++; }
        }
        if (f) fclose(f);
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = paths.size() == 1 ? llama_model_load_from_file(paths[0], mp)
                                            : llama_model_load_from_splits(paths.data(), paths.size(), mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)n_cells + 8; cp.n_batch = cp.n_ubatch = (uint32_t)n_cells;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.no_perf = true;
    if (tap_sub) { tapf = fopen((std::string(out) + ".taps").c_str(), "wb"); cp.cb_eval = cb; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model)), E = llama_model_n_embd_inp(model);
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    FILE * lo = fopen(out, "wb");
    std::vector<float> row(E);
    int p = 0, k = 0;
    int cell = 0;
    auto run = [&](int n) {
        cur_cell = cell; cell += n;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) { fprintf(stderr, "decode failed\n"); exit(1); }
        for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), 4, nv, lo);
    };
    for (const auto & it : items) {
        if (it.kind == 't') {
            llama_batch_ext_clear(b);
            int32_t idx = llama_batch_ext_add_token(b, 0, (llama_token)it.a);
            llama_pos ps[4] = {p, p, p, 0};
            llama_batch_ext_set_pos(b, idx, ps); llama_batch_ext_set_output_logits(b, idx, true);
            run(1); p++;
        } else {
            const int n = it.a * it.b;
            row.resize((size_t)n * E);
            llama_batch_ext_clear(b);
            for (int i = 0; i < n; i++, k++) {
                float * r = row.data() + (size_t)i * E;
                for (int d = 0; d < E; d++) r[d] = (float)(((long)k * 131 + (long)d * 71) % 257 - 128) / 256.0f;
                const llama_embd e = { r, 1, (size_t)E };
                int32_t idx = llama_batch_ext_add_embd(b, 0, e);
                llama_pos ps[4] = {p, p + i / it.a, p + i % it.a, 0};
                llama_batch_ext_set_pos(b, idx, ps); llama_batch_ext_set_output_logits(b, idx, true);
            }
            run(n);
            p += std::max(it.a, it.b);
        }
    }
    fclose(lo); if (tapf) fclose(tapf);
    printf("stock: %d cells, next position %d, vocab %d\n", n_cells, p, nv);
    return 0;
}
