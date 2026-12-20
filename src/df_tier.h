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
#endif
