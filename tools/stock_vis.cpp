// Stock llama.cpp as a witness for the vision encoder: the image embeddings mtmd gives for one picture,
// on the CPU, F32, no flash attention.
// usage: stock_vis [--threads N] [--tap SUBSTR] --vocab VOCAB.gguf --out OUT MMPROJ.gguf IMAGE.ppm
// IMAGE is a binary PPM (P6, maxval 255), so the pixels are the same bytes whatever decoded them.
// VOCAB is a vocabulary-only GGUF with the vision marker tokens (llama.cpp's models/ggml-vocab-qwen35.gguf):
// mtmd wraps the image in text markers and tokenizes them; only the image chunk is encoded here.
// OUT gets a text line "n_tokens n_embd" then n_tokens * n_embd binary32, token-major in the order mtmd gives
// (row by row of 2x2-merged patches).
// --tap writes every F32 graph tensor whose name contains SUBSTR ("*" for all) to OUT.taps:
// a text line "name n ne0 ne1 ne2 ne3", then n binary32.
// Build against a llama.cpp tree at the commit under test (S source, B build):
//   g++ -O2 -std=c++17 -I$S/include -I$S/ggml/include -I$S/tools/mtmd stock_vis.cpp \
//       -L$B/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$B/bin
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<std::string> taps;
static FILE * tapf = nullptr;
static bool cb(struct ggml_tensor * t, bool ask, void *) {
    bool hit = false;
    for (auto & s : taps) if (s == "*" || strstr(t->name, s.c_str())) hit = true;
    if (ask) return hit;
    if (!hit || t->type != GGML_TYPE_F32) return true;
    size_t n = ggml_nelements(t);
    std::vector<float> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n * 4);
    fprintf(tapf, "%s %zu %lld %lld %lld %lld\n", t->name, n, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    fwrite(buf.data(), 4, n, tapf); fputc('\n', tapf);
    return true;
}

static int ppm_num(FILE * f) {
    int c, v = 0, any = 0;
    while ((c = fgetc(f)) != EOF) {
        if (c == '#') { while ((c = fgetc(f)) != EOF && c != '\n') {} continue; }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { if (any) return v; continue; }
        if (c < '0' || c > '9') return -1;
        v = v * 10 + (c - '0'); any = 1;
        if (v > 1 << 20) return -1;
    }
    return any ? v : -1;
}

int main(int argc, char ** argv) {
    const char * vocab = nullptr, * out = nullptr;
    int threads = 4;
    std::vector<const char *> pos;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tap") && i + 1 < argc) taps.push_back(argv[++i]);
        else if (!strcmp(argv[i], "--vocab") && i + 1 < argc) vocab = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else pos.push_back(argv[i]);
    }
    if (!vocab || !out || pos.size() != 2) { fprintf(stderr, "usage: stock_vis [--threads N] [--tap S] --vocab V.gguf --out OUT MMPROJ.gguf IMAGE.ppm\n"); return 2; }

    FILE * pf = fopen(pos[1], "rb");
    if (!pf || fgetc(pf) != 'P' || fgetc(pf) != '6') { fprintf(stderr, "%s: not a P6 PPM\n", pos[1]); return 1; }
    int nx = ppm_num(pf), ny = ppm_num(pf), mx = ppm_num(pf);
    if (nx <= 0 || ny <= 0 || mx != 255) { fprintf(stderr, "%s: bad PPM header\n", pos[1]); return 1; }
    std::vector<unsigned char> rgb((size_t)nx * ny * 3);
    if (fread(rgb.data(), 1, rgb.size(), pf) != rgb.size()) { fprintf(stderr, "%s: short PPM\n", pos[1]); return 1; }
    fclose(pf);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab, mp);
    if (!model) { fprintf(stderr, "cannot load vocabulary %s\n", vocab); return 1; }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.n_threads = threads;
    cp.warmup = false;
    cp.print_timings = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (!taps.empty()) {
        tapf = fopen((std::string(out) + ".taps").c_str(), "wb");
        cp.cb_eval = cb; cp.cb_eval_user_data = nullptr;
    }
    mtmd_context * ctx = mtmd_init_from_file(pos[0], model, cp);
    if (!ctx) { fprintf(stderr, "cannot load %s\n", pos[0]); return 1; }

    mtmd_bitmap * bmp = mtmd_bitmap_init(nx, ny, rgb.data());
    mtmd_input_text txt = { mtmd_default_marker(), strlen(mtmd_default_marker()), false, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bl[1] = { bmp };
    if (mtmd_tokenize(ctx, chunks, &txt, bl, 1) != 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        size_t n = mtmd_input_chunk_get_n_tokens(c);
        if (mtmd_encode_chunk(ctx, c) != 0) { fprintf(stderr, "encode failed\n"); return 1; }
        const int n_embd = 2048;
        FILE * of = fopen(out, "wb");
        fprintf(of, "%zu %d\n", n, n_embd);
        fwrite(mtmd_get_output_embd(ctx), 4, n * n_embd, of);
        fclose(of);
        fprintf(stderr, "image %dx%d -> %zu tokens\n", nx, ny, n);
    }
    if (tapf) fclose(tapf);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    mtmd_free(ctx);
    llama_model_free(model);
    return 0;
}
