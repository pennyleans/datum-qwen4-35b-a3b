// Private paired GT smoke test. Input is one Datum probe row with a fixed two-pick budget.
#include "llama.h"

extern "C" {
#include "df.h"
}

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using clock_type = std::chrono::steady_clock;

static double elapsed(clock_type::time_point begin) {
    return std::chrono::duration<double>(clock_type::now() - begin).count();
}

static void require(bool ok, const char * text) {
    if (!ok) {
        std::fprintf(stderr, "refused: %s\n", text);
        std::exit(3);
    }
}

static std::string digest(const void * data, size_t size) {
    uint8_t bytes[32];
    char hex[65];
    df_sha256(data, size, bytes);
    df_hex(bytes, 32, hex);
    return hex;
}

static void logger(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        std::fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    require(argc == 4, "gt-native THREADS MAIN TABLE < prompt.ids");
    char * end;
    const long threads = std::strtol(argv[1], &end, 10);
    require(*argv[1] && !*end && threads >= 1 && threads <= 256, "threads");
    int n, budget;
    require(std::scanf("%d%d", &n, &budget) == 2 && n > 0 && n <= 32 && budget == -2, "probe header");
    std::vector<llama_token> tokens(n);
    for (auto & id : tokens) {
        require(std::scanf("%d", &id) == 1 && id >= 0, "token id");
    }
    char trailing;
    require(std::scanf(" %c", &trailing) == EOF, "extra input");
    const auto prompt = digest(tokens.data(), sizeof(llama_token)*n);

    llama_log_set(logger, nullptr);
    llama_backend_init();
    auto p = llama_model_default_params();
    p.n_gpu_layers = 0;
    p.load_mode = LLAMA_LOAD_MODE_MMAP;
    p.check_tensors = false; // GT canonical checks always run.
    p.use_extra_bufts = false;
    p.load_mtp = false;
    const char * files[] = { argv[2], argv[3] };
    std::fprintf(stderr, "GT CPU AVX2/FMA/F16C, mmap, GT validation, F32 KV, ctx=256 batch=32 threads=%ld, no MTP/FA\n", threads);
    auto start = clock_type::now();
    auto * model = llama_model_load_from_splits(files, 2, p);
    require(model, "load");
    const double load = elapsed(start);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    require(vocab > 0, "vocabulary");
    for (auto id : tokens) {
        require(id < vocab, "prompt id outside vocabulary");
    }
    std::fprintf(stderr, "GT model loaded in %.6f s, vocab=%d\n", load, vocab);

    auto opts = llama_context_default_params();
    opts.n_ctx = 256;
    opts.n_batch = opts.n_ubatch = 32;
    opts.n_threads = opts.n_threads_batch = (int) threads;
    opts.type_k = opts.type_v = GGML_TYPE_F32;
    opts.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    opts.offload_kqv = false;
    opts.op_offload = false;
    start = clock_type::now();
    auto * ctx = llama_init_from_model(model, opts);
    require(ctx, "context");
    auto * batch = llama_batch_ext_init(ctx);
    require(batch, "batch");
    const double setup = elapsed(start);

    int picks[2] = {};
    std::string hashes[2];
    double times[2];
    for (int step = 0; step < 2; ++step) {
        llama_batch_ext_clear(batch);
        const int count = step ? 1 : n;
        for (int i = 0; i < count; ++i) {
            const int pos = step ? n : i;
            const auto id = step ? picks[0] : tokens[i];
            require(llama_batch_ext_add_token(batch, 0, id) == i, "add token");
            require(llama_batch_ext_set_pos(batch, i, &pos), "position");
            require(llama_batch_ext_set_output_logits(batch, i, i == count - 1), "logits mask");
        }
        start = clock_type::now();
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "forward pass");
        const float * z = llama_get_logits_ith(ctx, -1);
        require(z, "missing logits");
        for (int i = 0; i < vocab; ++i) {
            require(std::isfinite(z[i]), "non-finite logit");
            if (z[i] > z[picks[step]]) {
                picks[step] = i;
            }
        }
        hashes[step] = digest(z, sizeof(float)*vocab);
        times[step] = elapsed(start);
        if (step) {
            std::fprintf(stderr, "decode 0 1 %s\n", hashes[1].c_str());
        }
        std::fprintf(stderr, "%s pick=%d logits=%s seconds=%.9f\n", step ? "decode" : "prefill",
                     picks[step], hashes[step].c_str(), times[step]);
    }
    std::printf("{\"row\":0,\"prompt\":\"%s\",\"last\":\"%s\",\"n\":%d,\"budget\":-2,"
                "\"prefill_s\":%.9f,\"decode_s\":%.9f,\"ids\":[%d,%d],\"decode_sha256\":[\"%s\"],"
                "\"load_s\":%.9f,\"setup_s\":%.9f,\"vocab\":%d,\"threads\":%ld,\"ctx\":256,\"batch\":32,"
                "\"kv\":\"f32\",\"mmap\":true,\"avx2\":true,\"avx512\":false,\"gpu_layers\":0,"
                "\"flash_attn\":false,\"mtp\":false,\"gt_validate\":true,\"pin\":\"18e1bd7\"}\n",
                prompt.c_str(), hashes[0].c_str(), n, times[0], times[1], picks[0], picks[1], hashes[1].c_str(),
                load, setup, vocab, threads);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
