/* Private GT1 placement experiment. The original expert number never changes. */
#ifndef DF_TIER_H
#define DF_TIER_H
typedef struct {
    unsigned long long host,gate,up,down;  /* device addresses, including the mapped backing bank */
    unsigned long long clock,age[256];
    int gstride,dstride,gbeg,dbeg,slots,backed;
    int rank[256],slot[256],owner[256];
    int gates[256],downs[256];            /* expert to physical index in each weight arena */
    int count,request[256];
#ifdef DF_TIER_PIPE
    unsigned long long boundary;
#endif
} df_tier;
#if defined(DF_TIER_ROUTE) && !defined(DF_TIER_RESOLVE)
#error "fused routing requires step picks"
#endif
#if defined(DF_TIER_HIT) && !defined(DF_TIER_RESOLVE)
#error "hit vote requires resolved step picks"
#endif
#if defined(DF_TIER_DIRECT) && !defined(DF_TIER_RESOLVE)
#error "direct projection requires step picks"
#endif
#ifdef DF_TIER_RESOLVE
#ifndef DF_TIER_STEP
#error "resolving the eight choices requires the one-token planner"
#endif
/* On a step at most eight requests are live. The next two octets in the
   same allocation carry the chosen physical rows until the next pass. */
enum { DF_GATE_IDS=8, DF_DOWN_IDS=16 };
#endif
#endif
