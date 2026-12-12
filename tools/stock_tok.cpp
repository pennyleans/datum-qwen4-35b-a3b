// Ground truth from stock llama.cpp: ids for each case of a file of records (u32 length, bytes).
// usage: stock_tok VOCAB.gguf CASES add_special parse_special   -> one line of ids per case
//        stock_tok VOCAB.gguf --pieces special                  -> one line per token: hex bytes of its piece
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "cannot load %s\n", argv[1]); return 3; }
    const llama_vocab *v = llama_model_get_vocab(m);
    if (!strcmp(argv[2], "--pieces")) {
        bool special = atoi(argv[3]) != 0;
        int n = llama_vocab_n_tokens(v);
        std::vector<char> b(1 << 16);
        for (int i = 0; i < n; i++) {
            int k = llama_token_to_piece(v, i, b.data(), (int)b.size(), 0, special);
            if (k < 0) { fprintf(stderr, "piece %d too long\n", i); return 4; }
            for (int j = 0; j < k; j++) printf("%02x", (unsigned char)b[j]);
            printf("\n");
        }
        return 0;
    }
    if (argc < 5) return 2;
    bool add = atoi(argv[3]) != 0, parse = atoi(argv[4]) != 0;
    FILE *f = fopen(argv[2], "rb");
    if (!f) return 3;
    for (;;) {
        unsigned char h[4];
        if (fread(h, 1, 4, f) != 4) break;
        uint32_t n = h[0] | h[1] << 8 | h[2] << 16 | (uint32_t)h[3] << 24;
        std::string s(n, 0);
        if (n && fread(&s[0], 1, n, f) != n) return 5;
        std::vector<llama_token> t(s.size() + 16);
        int k = llama_tokenize(v, s.data(), (int)s.size(), t.data(), (int)t.size(), add, parse);
        if (k < 0) { t.resize(-k); k = llama_tokenize(v, s.data(), (int)s.size(), t.data(), (int)t.size(), add, parse); }
        for (int i = 0; i < k; i++) printf(i ? " %d" : "%d", t[i]);
        printf("\n");
    }
    return 0;
}
