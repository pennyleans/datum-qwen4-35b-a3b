// Stock llama.cpp as a witness: binary32 logits of every position, on the CPU, F32 cache, no flash attention.
// usage: stock_ref [--batch] [--threads N] [--tap SUBSTR] --ids FILE --logits OUT MODEL.gguf [MORE.gguf ...]
// One token per decode unless --batch. Several files load as one model (the n-gram table file goes last).
// --tap writes every F32 graph tensor whose name contains SUBSTR ("*" for all) to OUT.taps:
// a text line "pos name n ne0 ne1 ne2 ne3", then n binary32.
// Build against a llama.cpp tree at the commit under test:
//   g++ -O2 -std=c++17 -I$S/include -I$S/ggml/include stock_ref.cpp -L$B/bin -lllama -lggml -lggml-base -Wl,-rpath,$B/bin
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<std::string> taps;
static FILE * tapf = nullptr;
static int cur_pos = 0;
static bool cb(struct ggml_tensor * t, bool ask, void *) {
    bool hit = false;
    for (auto & s : taps) if (s == "*" || strstr(t->name, s.c_str())) hit = true;
    if (ask) return hit;
    if (!hit || t->type != GGML_TYPE_F32) return true;
    size_t n = ggml_nelements(t);
    std::vector<float> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n * 4);
    fprintf(tapf, "%d %s %zu %lld %lld %lld %lld\n", cur_pos, t->name, n, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    fwrite(buf.data(), 4, n, tapf); fputc('\n', tapf);
    return true;
}

int main(int argc, char ** argv) {
    const char * ids = nullptr, * out = nullptr; std::vector<const char *> paths; bool whole = false; int threads = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids = argv[++i];
        else if (!strcmp(argv[i], "--logits") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--tap") && i + 1 < argc) taps.push_back(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch")) whole = true;
        else paths.push_back(argv[i]);
    }
    if (!ids || !out || paths.empty()) { fprintf(stderr, "usage: stock_ref [--batch] [--threads N] [--tap SUBSTR] --ids FILE --logits OUT MODEL.gguf [MORE.gguf ...]\n"); return 2; }
    std::vector<llama_token> tok; { FILE * f = fopen(ids, "r"); long v; while (f && fscanf(f, "%ld", &v) == 1) tok.push_back((llama_token)v); if (f) fclose(f); }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = paths.size() == 1 ? llama_model_load_from_file(paths[0], mp)
                                            : llama_model_load_from_splits(paths.data(), paths.size(), mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)tok.size() + 8; cp.n_batch = cp.n_ubatch = whole ? (uint32_t)tok.size() : 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.no_perf = true;
    if (!taps.empty()) { tapf = fopen((std::string(out) + ".taps").c_str(), "wb"); cp.cb_eval = cb; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE * lo = fopen(out, "wb");
    if (whole) {
        llama_batch b = llama_batch_init((int)tok.size(), 0, 1);
        for (size_t i = 0; i < tok.size(); i++) { b.token[i] = tok[i]; b.pos[i] = (llama_pos)i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
        b.n_tokens = (int)tok.size();
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        for (size_t i = 0; i < tok.size(); i++) fwrite(llama_get_logits_ith(ctx, (int)i), 4, nv, lo);
    } else {
        llama_batch b = llama_batch_init(1, 0, 1);
        for (size_t i = 0; i < tok.size(); i++) {
            cur_pos = (int)i;
            b.token[0] = tok[i]; b.pos[0] = (llama_pos)i; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1; b.n_tokens = 1;
            if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at %zu\n", i); return 1; }
            fwrite(llama_get_logits_ith(ctx, 0), 4, nv, lo);
        }
    }
    fclose(lo); if (tapf) fclose(tapf);
    printf("stock: %zu positions, vocab %d\n", tok.size(), nv);
    return 0;
}
