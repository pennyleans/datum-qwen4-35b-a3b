/* GGUF reader: header in memory, tensor data mapped read-only. Several files act as one set, read in
 * order: a key or a tensor name already seen in an earlier file of the set is taken from that file. */
#ifndef DF_GGUF_H
#define DF_GGUF_H
#include <stddef.h>
#include <stdint.h>

enum { DF_F32 = 0, DF_F16 = 1, DF_Q8_0 = 8, DF_Q4_K = 12, DF_Q5_K = 13, DF_Q6_K = 14,
       DF_IQ4_XS = 23, DF_I8 = 24, DF_I32 = 26, DF_BF16 = 30,
       /* LAW.md edition 3 (L-2b): balanced ternary blocks in cint PT5 bytes, private ids */
       DF_GT1_XS = 1001, DF_GT2_XS = 1002, DF_GT1_E128 = 1003, DF_GT2_E128 = 1004, DF_GT4_E128 = 1005 };
#define DF_IS_GT(t) ((t) >= DF_GT1_XS && (t) <= DF_GT4_E128)

typedef struct {
    const char *name;
    int type;                /* GGUF tensor type id */
    int n_dims;
    int64_t ne[4];           /* ne[0] fastest; unused dims are 1 */
    const uint8_t *data;
    size_t bytes;
} df_tensor;

typedef struct df_gguf df_gguf;

/* Opens and maps one file into the set (set may be NULL to start one). NULL on error, with a
 * message in err. */
df_gguf *df_gguf_open(df_gguf *set, const char *path, char *err, int cap);
void df_gguf_close(df_gguf *g);
/* Hands the host pages of the set's mappings back to the system, all but the nk byte ranges keep
 * (rounded out to whole pages): a page read later comes back from its file with the same bytes.
 * For a run whose weights now live on a card. Returns the bytes advised (0 where the system has
 * no such advice). */
size_t df_gguf_release(const df_gguf *g, const uint8_t *const *keep, const size_t *keep_n, int nk);

const df_tensor *df_gguf_tensor(const df_gguf *g, const char *name);
int df_gguf_n_tensors(const df_gguf *g);
const df_tensor *df_gguf_tensor_at(const df_gguf *g, int i);

/* Key lookup. Scalars of any integer, bool or float type convert; arrays give a count and a
 * typed view of the file bytes. Each returns 0 when the key is present and has a fitting type. */
int df_gguf_u64(const df_gguf *g, const char *key, uint64_t *v);
int df_gguf_f32(const df_gguf *g, const char *key, float *v);
int df_gguf_str(const df_gguf *g, const char *key, const char **s, size_t *n);
/* Array of scalars: elem_type is the GGUF value type id, p points at count packed elements. */
int df_gguf_arr(const df_gguf *g, const char *key, int *elem_type, uint64_t *count, const uint8_t **p);
uint64_t df_gguf_arr_u64(int elem_type, const uint8_t *p, uint64_t i);
/* Array of strings: p points at count packed entries, each a 64-bit little-endian length and its
 * bytes. The header was bounds-checked when the file was opened. */
int df_gguf_strs(const df_gguf *g, const char *key, uint64_t *count, const uint8_t **p);

/* The mapping of the set's i-th file (0 = the first opened): nonzero when there is none. */
int df_gguf_map(const df_gguf *g, int i, const uint8_t **p, size_t *n);
/* L-9: n bytes of zeroed memory on whole pages of their own (a card can wrap them without a copy), or NULL;
 * df_pages_free(p, n) gives them back. */
void *df_pages(size_t n);
void df_pages_free(void *p, size_t n);

/* Bytes of one row block and elements per block for a tensor type; 0 when unsupported. */
int df_type_block(int type, int *elems);
#endif
