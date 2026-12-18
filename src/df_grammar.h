/* JSON mode: the answer's text is one JSON value, checked byte by byte while it is drawn, so every id
 * that would break the value is never drawn. With a schema the value also follows it.
 *
 * The schema keywords checked: type (one or a list), enum, const, properties, required,
 * additionalProperties (false when properties are given and it is absent), items, minItems, maxItems,
 * minLength, maxLength, minimum, maximum, exclusiveMinimum, exclusiveMaximum, anyOf, oneOf (as anyOf),
 * allOf of one schema, $ref into #/$defs or #/definitions (recursion included), nullable.
 * Annotations (title, description, default, examples, format and the like) are read past. Any other
 * keyword refuses the schema, by name: an answer is never said to follow a schema it was not held to.
 * Without a schema the value is an object (OpenAI json_object, Ollama "json").
 *
 * When the answer thinks, the check starts after </think>. The answer ends as soon as the value is whole.
 * White space between tokens is one space, or a newline and at most 32 spaces or tabs (indent), so an answer
 * cannot run on in blank lines. */
#ifndef DF_GRAMMAR_H
#define DF_GRAMMAR_H
#include "df_chat.h"

typedef struct df_gvocab df_gvocab;         /* the bytes of every id, built once */
df_gvocab *df_gvocab_new(const df_chat *c);
void df_gvocab_free(df_gvocab *v);

typedef struct df_grammar df_grammar;
/* NULL with the reason in err when the schema is refused. v may be NULL for the text calls alone. */
df_grammar *df_grammar_new(const df_gvocab *v, const dj *schema, int thinking, char *err, int cap);
void df_grammar_free(df_grammar *g);
void df_grammar_push(df_grammar *g, int32_t id);                           /* the id drawn */
void df_grammar_allow(df_grammar *g, const int32_t *cand, int n, uint8_t *ok);
/* Bytes straight in (tests): 1 while they can still become a value of the schema. */
int df_grammar_text(df_grammar *g, const char *s, size_t n);
int df_grammar_done(const df_grammar *g);                                  /* 1: the value is whole */
#endif
