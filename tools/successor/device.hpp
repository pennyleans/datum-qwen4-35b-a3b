#pragma once
#include <cuda.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define TRY(f) do { CUresult rc=(f); if (rc!=CUDA_SUCCESS) { const char *msg=nullptr; cuGetErrorString(rc,&msg); \
    fprintf(stderr, "%s failed: %s\n",#f,msg); exit(2); } } while(0)
using byte = uint8_t;
using Vec = std::vector<byte>;
static CUdeviceptr upload(const void *p, size_t bytes) {
    CUdeviceptr d;
    TRY(cuMemAlloc(&d,bytes)); TRY(cuMemcpyHtoD(d,p,bytes));
    return d;
}
