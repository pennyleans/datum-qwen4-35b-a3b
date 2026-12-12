/* Host emulation of the device kernels: df_kern.cu compiled for the CPU and called once per
   thread index. With -DDF_EMU the CUDA backend (df_cuda.c) runs on this instead of a card,
   so the kernel source and the host wrappers are checked against df_ref.c without a GPU.
   A digest that then differs on a card is the card's arithmetic or the driver's compiler. */
#define DF_EMU
#include "df_kern.cu"
#include <string.h>

#define A(T, i) (*(T *)p[i])
typedef const float *cf;
typedef float *f;
#define T(name, ...) static void t_##name(void **p) { name(__VA_ARGS__); }
T(k_act_quant, A(cf, 0), A(i8 *, 1), A(f, 2), A(int *, 3), A(int, 4))
T(k_iq4xs_exact, A(const u8 *, 0), A(const i8 *, 1), A(cf, 2), A(f, 3), A(int, 4), A(int, 5))
T(k_q4k_exact, A(const u8 *, 0), A(const i8 *, 1), A(cf, 2), A(const int *, 3), A(f, 4), A(int, 5), A(int, 6))
T(k_iq4xs_float, A(const u8 *, 0), A(cf, 1), A(f, 2), A(int, 3), A(int, 4))
T(k_q4k_float, A(const u8 *, 0), A(cf, 1), A(f, 2), A(int, 3), A(int, 4))
T(k_bf16_matvec, A(const unsigned short *, 0), A(cf, 1), A(f, 2), A(int, 3), A(int, 4))
T(k_f32_matvec, A(cf, 0), A(cf, 1), A(f, 2), A(int, 3), A(int, 4))
T(k_stripes, A(cf, 0), A(f, 1), A(int, 2), A(int, 3))
T(k_tree, A(cf, 0), A(f, 1))
T(k_rmsnorm, A(cf, 0), A(cf, 1), A(cf, 2), A(f, 3), A(int, 4), A(float, 5))
T(k_exp, A(cf, 0), A(f, 1), A(int, 2))
T(k_max, A(cf, 0), A(f, 1), A(int, 2))
T(k_exp_sub, A(cf, 0), A(cf, 1), A(f, 2), A(int, 3))
T(k_div, A(f, 0), A(cf, 1), A(int, 2))
T(k_exp_bits, A(f, 0), A(u32, 1), A(int, 2))

#define E(name) {#name, t_##name}
static const struct { const char *name; void (*fn)(void **); } table[] = {
    E(k_act_quant), E(k_iq4xs_exact), E(k_q4k_exact), E(k_iq4xs_float), E(k_q4k_float),
    E(k_bf16_matvec), E(k_f32_matvec), E(k_stripes), E(k_tree), E(k_rmsnorm), E(k_exp),
    E(k_max), E(k_exp_sub), E(k_div), E(k_exp_bits)};

extern "C" void *df_emu_lookup(const char *name) {
    for (unsigned i = 0; i < sizeof table / sizeof table[0]; i++)
        if (!strcmp(name, table[i].name)) return (void *)table[i].fn;
    return 0;
}

extern "C" void df_emu_launch(void *fn, unsigned threads, void **params) {
    for (df_emu_tid = 0; df_emu_tid < (int)threads; df_emu_tid++) ((void (*)(void **))fn)(params);
}
