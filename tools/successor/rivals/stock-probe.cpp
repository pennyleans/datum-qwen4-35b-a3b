// Private Qwen4 qualification against llama.cpp 18e1bd7e. See README.md for the wire format.
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#include "sha256/sha256.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool ok, const char * reason) {
    if (!ok) {
        throw std::runtime_error(reason);
    }
}

static int number(const std::string & word) {
    int n = 0;
    auto end = word.data() + word.size();
    auto p = std::from_chars(word.data(), end, n);
    check(p.ec == std::errc{} && p.ptr == end && n >= -1048576 && n <= 1048576, "integer");
    return n;
}

static int option(const char * key, int fallback) {
    return getenv(key) ? number(getenv(key)) : fallback;
}

static std::string digest(const void * data, size_t bytes) {
    unsigned char hash[32];
    sha256_hash(hash, static_cast<const unsigned char *>(data), bytes);
    char text[65];
    for (int i = 0; i < 32; i++) {
        snprintf(text + 2*i, 3, "%02x", hash[i]);
    }
    return text;
}

struct memory_sample {
    long rss_kib = 0;
    long peak_kib = 0;
};

static memory_sample sample_rss() {
    memory_sample sample;
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status >> key) {
        if (key == "VmRSS:") {
            status >> sample.rss_kib;
        } else if (key == "VmHWM:") {
            status >> sample.peak_kib;
        }
        std::getline(status, key);
    }
    check(sample.rss_kib && sample.peak_kib, "RSS unavailable");
    return sample;
}

// Same line format as "tok MODEL pieces 1", including special tokens.
static void pieces(const char * path, const char * table) {
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    const char * files[] = {path, table};
    llama_model_ptr model(llama_model_load_from_splits(files, table ? 2 : 1, mp));
    check(bool(model), "vocab load");
    const auto * vocab = llama_model_get_vocab(model.get());
    char text[65536];
    for (int i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        int n = llama_token_to_piece(vocab, i, text, sizeof text, 0, true);
        check(n >= 0, "piece too long");
        for (int j = 0; j < n; j++) {
            printf("%02x", (unsigned char) text[j]);
        }
        check(putchar('\n') != EOF, "output");
    }
    check(!fflush(stdout) && !ferror(stdout), "output");
}

static void verify(const llama_vocab * vocab, int row, const std::vector<llama_token> & ids) {
    const char * dir = getenv("STOCK_TEXT_DIR");
    if (!dir) {
        return;
    }
    const auto path = std::string(dir) + "/" + std::to_string(row) + ".txt";
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto length = in.tellg();
    check(length > 0 && length <= 64*1024*1024, "missing, empty or oversized text");
    std::string prompt(length, '\0');
    in.seekg(0);
    check(bool(in.read(prompt.data(), length)), "prompt read");
    std::vector<llama_token> actual(ids.size());
    int n = llama_tokenize(vocab, prompt.data(), length, actual.data(), actual.size(), false, true);
    check(n == int(ids.size()) && ids == actual, "prompt tokenization mismatch");
}

static llama_token greedy(llama_context * ctx, int width, std::string * hash = nullptr) {
    const auto * z = llama_get_logits_ith(ctx, -1); // synchronizes device work
    check(z, "missing logits");
    int best = 0;
    for (int i = 0; i < width; i++) {
        check(std::isfinite(z[i]), "non-finite logit");
        if (z[i] > z[best]) {
            best = i;
        }
    }
    if (hash) {
        *hash = digest(z, width * sizeof(float));
    }
    return best;
}

static void decode(llama_context * ctx, llama_batch_ext * batch, const llama_token * ids, int n, llama_pos start) {
    for (int i = 0; i < n;) {
        int count = std::min(n - i, int(llama_n_batch(ctx)));
        llama_batch_ext_clear(batch);
        for (int j = 0; j < count; j++) {
            const llama_pos pos = start + i + j;
            check(llama_batch_ext_add_token(batch, 0, ids[i+j]) == j &&
                  llama_batch_ext_set_pos(batch, j, &pos), "batch token");
        }
        if (i + count == n) {
            check(llama_batch_ext_set_output_logits(batch, count-1, true), "batch output");
        }
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc) {
            fprintf(stderr, "llama_process returned %d at offset %d\n", rc, i);
            throw std::runtime_error("decode");
        }
        i += count;
    }
}

struct settings {
    const char * paths[2];
    ggml_backend_dev_t devices[2];
    llama_context_params params;
    int stop;
    int eos;
};

struct runtime {
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> overrides;
    llama_model_ptr model;
    llama_context_ptr context;
    size_t device_bytes = 0;
    size_t host_bytes = 0;
    int layers;
    int cpu_moe;
    const char * ple_type = nullptr;

    runtime(settings & s, int prefix, bool estimate) : cpu_moe(prefix) {
        auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        check(cpu, "CPU backend unavailable");
        patterns.emplace_back("^per_layer_token_embd\\.weight$");
        for (int i = 0; i < prefix; i++) {
            patterns.emplace_back("^blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
        }
        for (const auto & pattern : patterns) {
            overrides.push_back({pattern.c_str(), ggml_backend_dev_buffer_type(cpu)});
        }
        overrides.push_back({nullptr, nullptr});

        auto mp = llama_model_default_params();
        mp.devices = s.devices;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.n_gpu_layers = s.devices[0] ? -1 : 0;
        mp.tensor_buft_overrides = overrides.data();
        mp.no_alloc = estimate;
        mp.load_mode = estimate ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_AUTO;
        mp.lazy_mode = LLAMA_LAZY_MODE_ON;
        mp.load_mtp = false;
        model.reset(llama_model_load_from_splits(s.paths, s.paths[1] ? 2 : 1, mp));
        check(bool(model), "model load");
        layers = llama_model_n_layer(model.get());
        check(prefix <= layers, "CPU expert layer count");
        char arch[64];
        check(llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof arch) > 0 &&
              !strcmp(arch, "qwen4exp"), "expected qwen4exp");
        const int width = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        check(s.stop >= 0 && s.stop < width && s.eos >= 0 && s.eos < width, "stop tokens");
        context.reset(llama_init_from_model(model.get(), s.params));
        check(bool(context), "context init");
        check(llama_n_ctx_seq(context.get()) >= s.params.n_ctx, "context shrank");
        for (const auto & [type, size] : llama_get_memory_breakdown(context.get())) {
            fprintf(stderr, "buffer=%s model=%zu context=%zu compute=%zu\n",
                    ggml_backend_buft_name(type), size.model, size.context, size.compute);
            if (s.devices[0] && !ggml_backend_buft_is_host(type) && ggml_backend_buft_get_device(type) == s.devices[0]) {
                device_bytes += size.total();
            } else {
                host_bytes += size.total();
            }
        }
        check(!s.devices[0] || device_bytes > 0, "no GPU allocation reported");
        if (!estimate) {
            verify_placement(s.devices[0]);
        }
    }

    void verify_placement(ggml_backend_dev_t gpu) {
        auto tensor = [&](const std::string & name, bool host) {
            auto found = llama_quant_get_tensors(model.get(), name.c_str());
            check(found.size() == 1 && found.front()->buffer, "missing or duplicated tensor");
            auto * t = found.front();
            auto type = ggml_backend_buffer_get_type(t->buffer);
            fprintf(stderr, "placement %s %s %s\n", name.c_str(), ggml_type_name(t->type), ggml_backend_buft_name(type));
            auto dev = ggml_backend_buft_get_device(type);
            // CPU_REPACK belongs to the CPU but cannot be accessed like a plain host buffer.
            const bool on_cpu = ggml_backend_buft_is_host(type) || (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU);
            check(host ? on_cpu : (!on_cpu && dev == gpu), "tensor placement");
            return ggml_type_name(t->type);
        };
        ple_type = tensor("per_layer_token_embd.weight", true);
        for (int i = 0; i < layers; i++) {
            const auto block = "blk." + std::to_string(i) + ".";
            const bool host = !gpu || i < cpu_moe;
            tensor(block + "ffn_down_exps.weight", host);
            const auto merged = block + "ffn_gate_up_exps.weight";
            if (!llama_quant_get_tensors(model.get(), merged.c_str()).empty()) {
                tensor(merged, host);
            } else {
                tensor(block + "ffn_gate_exps.weight", host);
                tensor(block + "ffn_up_exps.weight", host);
            }
            tensor(block + "hc_attn_up.weight", !gpu);
        }
    }
};

// Project whole expert layers only. Reserve a fixed margin against free device memory.
static void calibrate(settings & s, int margin) {
    size_t free, total;
    ggml_backend_dev_memory(s.devices[0], &free, &total);
    check(free > size_t(margin)*1024*1024, "insufficient free memory");
    const size_t available = free - size_t(margin)*1024*1024;
    int lo = 0;
    int hi = -1;
    int best = -1;
    size_t projected = 0;
    do {
        int prefix = hi < 0 ? 0 : (lo + hi)/2;
        runtime trial(s, prefix, true);
        if (hi < 0) {
            hi = trial.layers;
        }
        fprintf(stderr, "fit cpu_moe=%d device_bytes=%zu available=%zu\n", prefix, trial.device_bytes, available);
        if (trial.device_bytes <= available) {
            projected = trial.device_bytes;
            best = prefix;
            hi = prefix - 1;
        } else {
            lo = prefix + 1;
        }
    } while (lo <= hi);
    check(best >= 0, "no projected fit at requested context");
    printf("{\"cpu_moe\":%d,\"projected_device_bytes\":%zu,\"free_bytes\":%zu,\"margin_mib\":%d,\"ctx\":%u}\n",
           best, projected, free, margin, s.params.n_ctx);
}

static void verify_cache(llama_memory_t memory, const settings & s) {
    int keys = 0, values = 0;
    for (auto * t : llama_memory_get_tensors(memory)) {
        const bool key = !strncmp(t->name, "cache_k_l", 9);
        const bool value = !strncmp(t->name, "cache_v_l", 9);
        auto type = ggml_backend_buffer_get_type(t->buffer);
        fprintf(stderr, "cache %s %s %s\n", t->name, ggml_type_name(t->type), ggml_backend_buft_name(type));
        if (key || value) {
            check(t->type == (key ? s.params.type_k : s.params.type_v), "KV format");
            check(!s.devices[0] || ggml_backend_buft_get_device(type) == s.devices[0], "KV offload");
            keys += key;
            values += value;
        }
    }
    check(keys && keys == values, "incomplete KV");
}

static void run(settings & s, runtime & rt) {
    using clock = std::chrono::steady_clock;
    auto * ctx = rt.context.get();
    auto * vocab = llama_model_get_vocab(rt.model.get());
    const int width = llama_vocab_n_tokens(vocab);
    auto * memory = llama_get_memory(ctx);
    check(memory, "missing cache");
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    check(bool(batch), "batch init");
    std::string word;
    int row = 0;
    while (std::cin >> word) {
        int n = number(word);
        check(bool(std::cin >> word), "missing budget");
        int budget = number(word);
        int limit = std::abs(budget);
        check(n > 0 && limit && n + limit - 1 <= int(s.params.n_ctx), "length or mode");
        fprintf(stderr, "row=%d n=%d budget=%d\n", row, n, budget);
        std::vector<llama_token> ids(n), out(limit);
        for (auto & id : ids) {
            check(bool(std::cin >> word), "short row");
            id = number(word);
            check(id >= 0 && id < width, "token");
        }
        verify(vocab, row, ids);
        std::string last;
        auto start = clock::now();
        llama_memory_clear(memory, true);
        decode(ctx, batch.get(), ids.data(), n, 0);
        out[0] = greedy(ctx, width, &last);
        auto first = clock::now();
        int k = 1;
        while (k < limit && (budget < 0 || (out[k-1] != s.stop && out[k-1] != s.eos))) {
            decode(ctx, batch.get(), &out[k-1], 1, n + k - 1);
            out[k++] = greedy(ctx, width);
        }
        auto end = clock::now();
        check(llama_memory_seq_pos_max(memory, 0) == n + k - 2, "filled depth mismatch");
        double prefill_s = std::chrono::duration<double>(first - start).count();
        double decode_s = std::chrono::duration<double>(end - first).count();
        const auto sample = sample_rss();
        if (row == 0) {
            verify_cache(memory, s);
        }
        printf("{\"row\":%d,\"prompt\":\"%s\",\"last\":\"%s\",\"n\":%d,\"budget\":%d,"
               "\"prefill_s\":%.9f,\"decode_s\":%.9f,\"loss_sum\":0,\"hits\":0,"
               "\"ttft_s\":%.9f,\"decode_tokens\":%d,\"rss_kib\":%ld,\"peak_rss_kib\":%ld,"
               "\"ctx\":%u,\"batch\":%u,\"ubatch\":%u,\"threads\":%d,\"cpu_moe\":%d,"
               "\"device\":\"%s\",\"device_bytes\":%zu,\"kv\":\"%s\",\"vocab\":%d,"
               "\"ple_cpu\":\"%s\",\"text_verified\":%s,\"ids\":[",
               row++, digest(ids.data(), ids.size()*sizeof(llama_token)).c_str(), last.c_str(), n, budget,
               prefill_s, decode_s, prefill_s, k-1, sample.rss_kib, sample.peak_kib,
               llama_n_ctx_seq(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx), llama_n_threads(ctx), rt.cpu_moe,
               s.devices[0] ? "CUDA0" : "CPU", rt.device_bytes, ggml_type_name(s.params.type_k), width,
               rt.ple_type, getenv("STOCK_TEXT_DIR") ? "true" : "false");
        for (int i = 0; i < k; i++) {
            printf("%s%d", i ? "," : "", out[i]);
        }
        check(puts("]}") >= 0 && !fflush(stdout), "output");
    }
    check(row > 0 && std::cin.eof() && !std::cin.bad(), "empty or broken input");
}

int main(int argc, char ** argv) {
    bool dump = (argc == 3 || argc == 4) && !strcmp(argv[1], "pieces");
    if (!dump && argc != 9 && argc != 10) {
        fprintf(stderr, "stock-probe cpu|cuda 0|8 CTX BATCH STOP1 STOP2 0 MODEL [TABLE]\n");
        fprintf(stderr, "stock-probe pieces MODEL [TABLE]\n");
        return 2;
    }
    llama_backend_init();
    try {
        if (dump) {
            pieces(argv[2], argv[3]);
            llama_backend_free();
            return 0;
        }
        const bool cuda = !strcmp(argv[1], "cuda");
        const int kv = number(argv[2]), ctx = number(argv[3]), batch = number(argv[4]);
        const int threads = option("STOCK_THREADS", 4), ubatch = option("STOCK_UBATCH", 512);
        const int prefix = option("STOCK_CPU_MOE", 0), margin = option("STOCK_FIT_MIB", -1);
        check((cuda || !strcmp(argv[1], "cpu")) && (kv == 0 || kv == 8) && number(argv[7]) == 0, "mode");
        check(ctx > 0 && batch > 0 && threads > 0 && ubatch > 0 && prefix >= 0 && prefix <= 256, "options");
        check(!getenv("STOCK_FIT_MIB") || (cuda && margin >= 0 && !getenv("STOCK_CPU_MOE")), "fit options");
        auto gpu = cuda ? ggml_backend_dev_by_name("CUDA0") : nullptr;
        check(!cuda || gpu, "CUDA0 unavailable");
        settings s{{argv[8], argv[9]}, {gpu, nullptr}, llama_context_default_params(), number(argv[5]), number(argv[6])};
        s.params.n_ctx = ctx;
        s.params.n_batch = batch;
        s.params.n_ubatch = std::min(ubatch, batch);
        s.params.n_threads = s.params.n_threads_batch = threads;
        s.params.type_k = s.params.type_v = kv == 8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        s.params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        s.params.offload_kqv = cuda;
        fprintf(stderr, "device=%s model=%s table=%s ctx=%d batch=%d ubatch=%u threads=%d kv=%s cpu_moe=%d\n",
                gpu ? ggml_backend_dev_description(gpu) : "CPU", argv[8], argv[9] ? argv[9] : "embedded",
                ctx, batch, s.params.n_ubatch, threads, ggml_type_name(s.params.type_k), prefix);
        check(!getenv("STOCK_ESTIMATE") || option("STOCK_ESTIMATE", 0) == 1, "estimate option");
        if (getenv("STOCK_ESTIMATE")) {
            check(margin < 0, "conflicting modes");
            runtime trial(s, prefix, true);
            printf("{\"cpu_moe\":%d,\"projected_device_bytes\":%zu,\"projected_host_bytes\":%zu,"
                   "\"layers\":%d,\"ctx\":%u,\"vocab\":%d}\n",
                   prefix, trial.device_bytes, trial.host_bytes, trial.layers, llama_n_ctx_seq(trial.context.get()),
                   llama_vocab_n_tokens(llama_model_get_vocab(trial.model.get())));
        } else if (margin >= 0) {
            calibrate(s, margin);
        } else {
            runtime rt(s, prefix, false);
            run(s, rt);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "refused: %s\n", e.what());
        llama_backend_free();
        return 3;
    }
    llama_backend_free();
}
