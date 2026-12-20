// Reuse the pinned architecture tests for a four-block CPU-only Qwen4 MoE fixture.
#define main stock_test_main
#include "../tests/test-llama-archs.cpp"
#undef main

static void fill(ggml_tensor * t, void * dest) {
    std::mt19937 rng(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> gen(0.0f, 0.02f);
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    auto * data = static_cast<float *>(t->data);
    for (int64_t i = 0; i < ggml_nelements(t); i++) {
        data[i] = gen(rng);
    }
    gguf_add_tensor(static_cast<gguf_context *>(dest), t);
}

int main() {
    llama_backend_init();
    auto meta = get_gguf_ctx(LLM_ARCH_QWEN4EXP, true, 4);
    gguf_context_ptr output(gguf_init_empty());
    gguf_set_kv(output.get(), meta.get());
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_init_from_user(meta.get(), fill, output.get(), mp));
    if (!model || !gguf_write_to_file(output.get(), "model.gguf", false)) {
        return 2;
    }
    gguf_context_ptr ple(gguf_init_empty());
    auto * table = llama_quant_get_tensors(model.get(), "per_layer_token_embd.weight").at(0);
    gguf_add_tensor(ple.get(), table);
    if (!gguf_write_to_file(ple.get(), "ple.gguf", false)) {
        return 3;
    }
    model.reset();
    llama_backend_free();
}
