/* JSON for the chat layer and the server: a parser to a tree that keeps key order, and a byte buffer
 * that writes JSON. Strings are UTF-8 bytes; numbers keep their text. */
#ifndef DF_JSON_H
#define DF_JSON_H
#include <stddef.h>
#include <stdint.h>

typedef enum { DJ_NULL, DJ_FALSE, DJ_TRUE, DJ_NUM, DJ_STR, DJ_ARR, DJ_OBJ } dj_type;
typedef struct dj {
    dj_type t;
    char *s; size_t n;          /* a string's bytes (NUL-terminated) or a number's text */
    char *key; size_t kn;       /* the key, inside an object */
    struct dj *kid, *next;      /* first member of an array or object; the next member */
} dj;

dj *dj_parse(const char *text, size_t n, char *err, int cap);   /* NULL on a syntax error, with where */
void dj_free(dj *v);
dj *dj_get(const dj *obj, const char *key);                     /* NULL when absent or obj is not an object */
const char *dj_str(const dj *v);                                /* NULL unless a string */
double dj_num(const dj *v, double dflt);                        /* dflt unless a number */
int dj_bool(const dj *v, int dflt);                             /* dflt unless true or false */
int dj_count(const dj *v);                                      /* members of an array or object */

/* A growing byte buffer. Writes never fail visibly: out of memory sets bad and drops the rest. */
typedef struct { char *p; size_t n, cap; int bad; } db;
void db_put(db *b, const void *s, size_t n);
void db_s(db *b, const char *s);
void db_printf(db *b, const char *fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
void db_str(db *b, const char *s, size_t n);        /* a JSON string of these bytes */
/* v as Python's json.dumps(v, ensure_ascii=False) writes it: ", " and ": " separators, numbers as Python
 * prints them, so a tool schema renders to the bytes the upstream chat encoder gives. */
void db_pyjson(db *b, const dj *v);
void db_json(db *b, const dj *v);                   /* compact */
void db_free(db *b);
#endif
