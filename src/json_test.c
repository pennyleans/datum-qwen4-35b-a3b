/* JSON mode cases: a schema, a text, and what the check must say of it. Exit 0 when every case holds.
 * want: 2 the text is a whole value, 1 a value can still follow from it, 0 refused at some byte,
 * -1 the schema itself is refused. */
#include "df_grammar.h"
#include "df_chat.h"
#include <stdio.h>
#include <string.h>

typedef struct { const char *schema, *text; int want; } tcase;

static const tcase CASES[] = {
    /* json_object mode: any object */
    {NULL, "{}", 2}, {NULL, " \n{\"a\": [1, 2.5e-3, true, null, \"x\\u00e9\\n\"], \"b\": {\"c\": -0}}", 2},
    {NULL, "[1]", 0}, {NULL, "\"s\"", 0}, {NULL, "{\"a\":1,}", 0}, {NULL, "{\"a\" 1}", 0}, {NULL, "{\"a\":01}", 0},
    {NULL, "{\"a\":1} x", 0}, {NULL, "{\"a\":\"\x01\"}", 0}, {NULL, "{\"a\":\"\\q\"}", 0}, {NULL, "{\"a\":\"\xc3\"}", 0},
    {NULL, "{\"a\":\"\xed\xa0\x80\"}", 0}, {NULL, "{\"a\":\"\xf0\x9f\x98\x80\"}", 2}, {NULL, "{\"a\": tru", 1}, {NULL, "{\"a\": trux", 0},
    {NULL, "{\"a\":1.}", 0}, {NULL, "{\"a\":1e}", 0}, {NULL, "{\"a\":-}", 0}, {NULL, "{\"a\":1E+05}", 2}, {NULL, "{\"a\": 12", 1},
    {NULL, "{                                                                  }", 0},
    {NULL, "{\n  \"a\": [\n    1,\n\t\t2\n  ]\n}", 2}, {NULL, "{  }", 0}, {NULL, "{\n\n}", 0}, {NULL, "{\r\n}", 0}, {NULL, "{}\n", 0},
    {NULL, "\n\n{}", 2}, {NULL, "\n\n\n\n\n\n\n\n\n{}", 0},
    /* types and objects */
    {"{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"age\":{\"type\":\"integer\"}},\"required\":[\"name\"]}",
     "{\"name\": \"Ada\", \"age\": 36}", 2},
    {"{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"age\":{\"type\":\"integer\"}},\"required\":[\"name\"]}",
     "{\"age\": 36, \"name\": \"Ada\"}", 2},
    {"{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"age\":{\"type\":\"integer\"}},\"required\":[\"name\"]}", "{\"age\": 36}", 0},
    {"{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"age\":{\"type\":\"integer\"}},\"required\":[\"name\"]}", "{\"age\": 3.5", 0},
    {"{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"}}}", "{\"nam\": 1", 0},
    {"{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"}}}", "{\"name\": \"a\", \"name\"", 0},
    {"{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"}}}", "{\"name\": \"a\",", 0},
    {"{\"type\":\"object\",\"properties\":{\"a\":{}},\"additionalProperties\":{\"type\":\"number\"}}", "{\"a\": [], \"zz\": 4}", 2},
    {"{\"type\":\"object\",\"properties\":{\"a\":{}},\"additionalProperties\":{\"type\":\"number\"}}", "{\"zz\": \"4\"", 0},
    {"{\"type\":\"object\",\"properties\":{\"a\":{}},\"additionalProperties\":true}", "{\"a\": 1, \"a\"", 0},
    {"{\"type\":\"object\"}", "{\"anything\": {\"goes\": [null]}}", 2},
    {"{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":12},\"minItems\":2,\"maxItems\":3}", "[1, 12]", 2},
    {"{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":12},\"minItems\":2,\"maxItems\":3}", "[1]", 0},
    {"{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":12},\"minItems\":2,\"maxItems\":3}", "[1,2,3,", 0},
    {"{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":12},\"minItems\":2,\"maxItems\":3}", "[13", 0},
    {"{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":12},\"minItems\":2,\"maxItems\":3}", "[0", 0},
    {"{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":12},\"minItems\":2,\"maxItems\":3}", "[1", 1},
    {"{\"type\":\"array\",\"items\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":12},\"minItems\":2,\"maxItems\":3}", "[-", 0},
    {"{\"type\":\"integer\",\"minimum\":-5,\"exclusiveMaximum\":100}", "-5", 2},
    {"{\"type\":\"integer\",\"minimum\":-5,\"exclusiveMaximum\":100}", "99", 2},
    {"{\"type\":\"integer\",\"minimum\":-5,\"exclusiveMaximum\":100}", "100", 0},
    {"{\"type\":\"integer\",\"minimum\":-5,\"exclusiveMaximum\":100}", "-6", 0},
    {"{\"type\":\"number\",\"minimum\":0,\"maximum\":0.3}", "0.3", 2},
    {"{\"type\":\"number\",\"minimum\":0,\"maximum\":0.3}", "0.31", 0},
    {"{\"type\":\"number\",\"minimum\":0,\"maximum\":0.3}", "0.29999", 2},
    {"{\"type\":\"number\",\"exclusiveMaximum\":0}", "0", 0},
    {"{\"type\":\"number\",\"exclusiveMaximum\":0}", "-0.001", 2},
    {"{\"type\":\"number\",\"minimum\":0}", "1e5", 0},
    {"{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}", "\"\xc3\xa9\\n\"", 2},
    {"{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}", "\"a\"", 0},
    {"{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}", "\"abcd", 0},
    {"{\"type\":[\"string\",\"null\"]}", "null", 2}, {"{\"type\":[\"string\",\"null\"]}", "\"x\"", 2}, {"{\"type\":[\"string\",\"null\"]}", "1", 0},
    {"{\"type\":\"boolean\"}", "false", 2}, {"{\"type\":\"boolean\"}", "fals", 1},
    {"{\"enum\":[\"red\",\"green\",1,null]}", "\"green\"", 2}, {"{\"enum\":[\"red\",\"green\",1,null]}", "\"gree\"", 0},
    {"{\"enum\":[\"red\",\"green\",1,null]}", "1", 2}, {"{\"enum\":[\"red\",\"green\",1,null]}", "2", 0},
    {"{\"const\":{\"a\":[1,2]}}", "{\"a\":[1,2]}", 2}, {"{\"type\":\"string\",\"nullable\":true}", "null", 2},
    /* unions, references, recursion */
    {"{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"circle\"},\"r\":{\"type\":\"number\"}},\"required\":[\"kind\",\"r\"]},"
     "{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"square\"},\"side\":{\"type\":\"number\"}},\"required\":[\"kind\",\"side\"]}]}",
     "{\"kind\": \"square\", \"side\": 2}", 2},
    {"{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"circle\"},\"r\":{\"type\":\"number\"}},\"required\":[\"kind\",\"r\"]},"
     "{\"type\":\"object\",\"properties\":{\"kind\":{\"const\":\"square\"},\"side\":{\"type\":\"number\"}},\"required\":[\"kind\",\"side\"]}]}",
     "{\"kind\": \"square\", \"r\"", 0},
    {"{\"$defs\":{\"node\":{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"integer\"},\"next\":{\"anyOf\":[{\"$ref\":\"#/$defs/node\"},{\"type\":\"null\"}]}},"
     "\"required\":[\"v\",\"next\"]}},\"$ref\":\"#/$defs/node\"}", "{\"v\":1,\"next\":{\"v\":2,\"next\":null}}", 2},
    {"{\"$defs\":{\"node\":{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"integer\"},\"next\":{\"anyOf\":[{\"$ref\":\"#/$defs/node\"},{\"type\":\"null\"}]}},"
     "\"required\":[\"v\",\"next\"]}},\"$ref\":\"#/$defs/node\"}", "{\"v\":1,\"next\":{\"v\":2}}", 0},
    {"{\"type\":\"object\",\"properties\":{\"tags\":{\"type\":\"array\",\"items\":{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"string\",\"maxLength\":1}]}}}}",
     "{\"tags\": [\"a\", \"b\", \"c\", \"d\", \"e\", \"f\", \"g\", \"h\", \"i\", \"j\"]}", 2},
    {"{\"title\":\"T\",\"description\":\"d\",\"type\":\"object\",\"properties\":{\"when\":{\"type\":\"string\",\"format\":\"date-time\"}}}", "{\"when\":\"x\"}", 2},
    /* refused schemas */
    {"{\"type\":\"string\",\"pattern\":\"^a\"}", "\"a\"", -1}, {"{\"type\":\"object\",\"required\":[\"x\"]}", "{}", -1},
    {"{\"$ref\":\"https://example.com/s.json\"}", "{}", -1}, {"{\"type\":\"integer\",\"minimum\":3,\"maximum\":2}", "3", -1},
    {"{\"type\":\"bogus\"}", "1", -1}, {"{\"allOf\":[{\"type\":\"object\"},{\"required\":[\"a\"]}]}", "{}", -1},
    {"{\"enum\":[]}", "1", -1},
    /* review cases: repeated type names, keywords beside one that decides alone, cycles, sizes */
    {"{\"type\":[\"object\",\"object\"]}", "{}", -1}, {"{\"type\":\"string\",\"enum\":[1,\"a\"]}", "1", 0},
    {"{\"type\":\"string\",\"enum\":[1,\"a\"]}", "\"a\"", 2}, {"{\"type\":\"integer\",\"enum\":[\"a\"]}", "1", -1},
    {"{\"$defs\":{\"s\":{\"type\":\"string\"}},\"$ref\":\"#/$defs/s\",\"maxLength\":3}", "\"abcdef\"", -1},
    {"{\"type\":\"object\",\"properties\":{\"a\":{}},\"anyOf\":[{\"type\":\"string\"},{\"type\":\"null\"}]}", "\"x\"", -1},
    {"{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"null\"}],\"default\":null,\"title\":\"T\"}", "null", 2},
    {"{\"$defs\":{\"a\":{\"$ref\":\"#/$defs/b\"},\"b\":{\"$ref\":\"#/$defs/a\"}},\"$ref\":\"#/$defs/a\"}", "1", -1},
    {"{\"$ref\":\"#anything\"}", "{}", -1},
    {"{\"anyOf\":[{\"const\":1},{\"const\":2},{\"const\":3},{\"const\":4},{\"const\":5},{\"const\":6},{\"const\":7},{\"const\":8},{\"const\":9}]}", "9", -1},
    {"{\"type\":\"object\",\"properties\":{\"age\":{\"type\":\"integer\"}}}", "{\"\\u0061ge\": \"x\"}", 0},
    {"{\"type\":\"number\",\"minimum\":0}", "123456789012345.", 0}, {"{\"type\":\"number\",\"minimum\":0}", "123456789012345", 2},
    {"{\"type\":\"number\"}", "1234567890123456789012345678901234567890.", 0},
    {"{\"type\":\"number\",\"exclusiveMinimum\":0,\"maximum\":1}", "0.00000000000000", 0},
    {"{\"type\":\"number\",\"exclusiveMinimum\":0,\"maximum\":1}", "0.00000000000001", 2},
    {"{\"type\":\"number\",\"exclusiveMinimum\":0,\"maximum\":1}", "0.0000000000000", 1},
};

int main(void) {
    int bad = 0, n = (int)(sizeof CASES / sizeof CASES[0]);
    for (int i = 0; i < n; i++) {
        const tcase *t = &CASES[i];
        char err[256] = "";
        dj *s = t->schema ? dj_parse(t->schema, strlen(t->schema), err, sizeof err) : NULL;
        if (t->schema && !s) { printf("case %d: the schema does not parse: %s\n", i, err); bad++; continue; }
        df_grammar *g = df_grammar_new(NULL, s, 0, err, sizeof err);
        int got = !g ? -1 : !df_grammar_text(g, t->text, strlen(t->text)) ? 0 : df_grammar_done(g) ? 2 : 1;
        if (got != t->want) { printf("case %d: got %d, want %d: %s | %s %s\n", i, got, t->want, t->schema ? t->schema : "(object)", t->text, g ? "" : err); bad++; }
        df_grammar_free(g);
        dj_free(s);
    }
    /* a tool call's arguments take the tool's types: a string parameter stays a string even when it parses */
    static const char tools[] = "[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\",\"properties\":"
        "{\"path\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"},\"opt\":{\"type\":[\"string\",\"null\"]},"
        "\"tag\":{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"null\"}]},\"note\":{\"type\":\"string\",\"nullable\":true},"
        "\"cmd\":{\"type\":\"string\"},\"ref\":{\"$ref\":\"#/$defs/x\"},\"mode\":{\"enum\":[\"a\",1]}}}}}]";
    static const char call[] = "\n<function=read>\n<parameter=path>\n2024\n</parameter>\n<parameter=limit>\n10\n</parameter>\n"
        "<parameter=opt>\nnull\n</parameter>\n<parameter=more>\n[1]\n</parameter>\n<parameter=tag>\n2024\n</parameter>\n"
        "<parameter=note>\nnull\n</parameter>\n<parameter=cmd>\n\"/opt/my app/run.sh\"\n</parameter>\n<parameter=ref>\n7\n</parameter>\n"
        "<parameter=mode>\n1\n</parameter>\n</function>\n";
    static const char want[] = "{\"path\":\"2024\",\"limit\":10,\"opt\":null,\"more\":[1],\"tag\":\"2024\",\"note\":null,"
        "\"cmd\":\"\\\"/opt/my app/run.sh\\\"\",\"ref\":7,\"mode\":1}";
    char err[256] = "";
    dj *tl = dj_parse(tools, strlen(tools), err, sizeof err);
    db name = {0}, args = {0};
    n++;
    if (!tl || df_chat_call(call, strlen(call), tl, &name, &args) || args.n != strlen(want) || memcmp(args.p, want, args.n)) {
        printf("tool call arguments: got %.*s, want %s\n", (int)args.n, args.p ? args.p : "", want); bad++;
    }
    db_free(&name); db_free(&args); dj_free(tl);
    /* calls left at the end of a reasoning the model never closed */
    static const char sh_tools[] = "[{\"type\":\"function\",\"function\":{\"name\":\"shell\",\"parameters\":{\"type\":\"object\",\"properties\":"
        "{\"command\":{\"type\":\"string\"},\"workdir\":{\"type\":\"string\"}}}}},{\"type\":\"function\",\"function\":{\"name\":\"read\"}}]";
#define SH "<function=shell>\n<parameter=command>\nls -la tests/ && pwd\n</parameter>\n<parameter=workdir>\n/w/t3\n</parameter>\n</function>"
#define RD "<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>"
    static const struct { const char *r; int calls; size_t cut; } tails[] = {
        {SH, 1, 0},                                                   /* the whole reasoning is the call */
        {"Let me look.\n" SH "\n\n", 1, 12},                          /* thought, then the call */
        {"Two reads.\n<tool_call>\n" RD "\n</tool_call>\n<tool_call>\n" SH "\n</tool_call>", 2, 10},
        {"Plan.\n" SH "\nThen I will write the file.", 0, 0},         /* prose after it: a thought about a call */
        {"Plan.\n<function=write>\n<parameter=path>\nx\n</parameter>\n</function>", 0, 0},   /* not one of the tools */
        {"Plan.\n<function=shell>\n<parameter=command>\nls\n</parameter>\n", 0, 0},           /* not closed */
        {"no calls here", 0, 0},
    };
    dj *st = dj_parse(sh_tools, strlen(sh_tools), err, sizeof err);
    for (size_t i = 0; i < sizeof tails / sizeof *tails; i++) {
        size_t at[16], to[16], cut = 0;
        n++;
        int k = st ? df_chat_tail_calls(tails[i].r, strlen(tails[i].r), st, &cut, at, to, 16) : -1;
        if (k != tails[i].calls || (k && cut != tails[i].cut)) { printf("tail calls %zu: got %d (cut %zu), want %d (cut %zu)\n", i, k, cut, tails[i].calls, tails[i].cut); bad++; continue; }
        if (i == 2 && (strncmp(tails[i].r + at[0], "<function=read>", 15) || strncmp(tails[i].r + at[1], "<function=shell>", 16))) { printf("tail calls %zu: out of order\n", i); bad++; }
        if (i == 0) {
            db m = {0}, nm = {0}, ar = {0};
            db_s(&m, "\n"); db_put(&m, tails[i].r + at[0], to[0] - at[0]); db_s(&m, "\n");
            static const char want_sh[] = "{\"command\":\"ls -la tests/ && pwd\",\"workdir\":\"/w/t3\"}";
            if (df_chat_call(m.p, m.n, st, &nm, &ar) || ar.n != strlen(want_sh) || memcmp(ar.p, want_sh, ar.n)) { printf("tail calls 0: arguments %.*s\n", (int)ar.n, ar.p ? ar.p : ""); bad++; }
            db_free(&m); db_free(&nm); db_free(&ar);
        }
    }
    dj_free(st);
    printf("%d of %d JSON mode cases hold\n", n - bad, n);
    return bad != 0;
}
