// Copy only test-owned bytes. Compare ordinary uploads and the mapped host path.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>

#define CUDA(call) do { cudaError_t status=(call);if(status!=cudaSuccess){ \
    fprintf(stderr,"%s failed at %d\n",cudaGetErrorString(status),__LINE__);return 2;} } while(0)
using word=uint32_t;
__global__ void gather(const uint4 *s,uint4 *d,size_t count) {
    for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x)
        d[i]=s[i];
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    FILE *file=fopen(argv[1],"rb");
    if(!file)return 2;
    constexpr size_t MiB=1024*1024,chunk=128*MiB;
    CUDA(cudaSetDeviceFlags(cudaDeviceMapHost));
    size_t free,total;
    CUDA(cudaMemGetInfo(&free,&total));
    if(free<14ull*1024*MiB)return 2;
    size_t blocks=std::min<size_t>(112,(free-1024*MiB)/chunk);
    word *bank,*src,*out,*alias;
    CUDA(cudaMalloc(&bank,blocks*chunk));
    CUDA(cudaHostAlloc(&src,chunk,cudaHostAllocMapped));
    CUDA(cudaHostGetDevicePointer(&alias,src,0));
    CUDA(cudaMallocHost(&out,chunk));
    printf("sample_mib=%zu free_before_mib=%zu\n",blocks*chunk/MiB,free/MiB);
    size_t errors=0;
    for(int round=0;round<4;round++){
        size_t wrong=0;
        auto read_chunk=[&](){
            if(fread(src,1,chunk,file)!=chunk)exit(2);
            if(round>=2)for(size_t j=0;j<chunk/4;j++)src[j]=~src[j];
        };
        rewind(file);
        for(size_t i=0;i<blocks;i++){
            read_chunk();
            word *dst=bank+i*(chunk/4);
            if(round%2==0) {
                CUDA(cudaMemcpy(dst,src,chunk,cudaMemcpyHostToDevice));
            } else {
                gather<<<12,256>>>((const uint4*)alias,(uint4*)dst,chunk/16);
                CUDA(cudaGetLastError());
                CUDA(cudaDeviceSynchronize());
            }
        }
        rewind(file);
        for(size_t i=0;i<blocks;i++){
            read_chunk();
            CUDA(cudaMemcpy(out,bank+i*(chunk/4),chunk,cudaMemcpyDeviceToHost));
            if(memcmp(src,out,chunk))for(size_t j=0;j<chunk/4;j++)wrong+=src[j]!=out[j];
        }
        errors+=wrong;
        printf("round=%d path=%s inverted=%d wrong_words=%zu\n",round,
               round%2?"mapped":"upload",int(round>=2),wrong);
        fflush(stdout);
    }
    fclose(file);
    CUDA(cudaFree(bank));CUDA(cudaFreeHost(src));CUDA(cudaFreeHost(out));
    return errors!=0;
}
