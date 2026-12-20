/* Older MinGW CRTs omit C11 timespec_get. Use the same monotonic clock as Unix. */
#include <time.h>
#include <pthread.h>
#ifndef TIME_UTC
#define TIME_UTC 1
#define timespec_get(t, base) (clock_gettime(CLOCK_MONOTONIC, (t)) == 0 ? (base) : 0)
#endif
