#include "read_v.cuh"

// Synthetic Q4 cache and score rows. No model files needed.
static __device__ unsigned sample_bits(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

static __global__ void fill_cache(Block4 *blocks, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Block4 &b = blocks[i];
    unsigned u = sample_bits(i + 51);
    b.s = __float2half_rn((1 + (u & 1023)) * 0x1p-11f);
    b.o = __float2half_rn(-float((u >> 10) & 1023) * 0x1p-6f);
    for (int j = 0; j < 16; ++j)
        b.bytes[j] = u8(sample_bits(16*i + j + 13));
}

static __global__ void fill_scores(float *scores, int start, int stride) {
    const int r = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= stride) return;
    const int i = r * stride + j;
    const unsigned u = sample_bits(i + 91);
    // Poison the causally masked tail so reading a future position fails.
    scores[i] = j > start + r / 32 ? __uint_as_float(0x7fc00001u)
              : (u % 29 == 1 ? -130.f : (int(u & 65535) - 32768) * 0x1p-12f);
}

#include "stripe.cuh"
int main(){
  Pool p;
  int cap=131072;
  Cache c{nullptr,p.make<Block4>(cap*16),cap};
  auto pack=p.make<u32>(cap*40);auto s=p.make<float>(32*32*cap);
  auto o=p.make<float>(32*Q+32);auto r=p.make<float>(32*Q);
  fill_cache<<<cap/16,256>>>(c.global,cap*16);
  int tests=0;
  for(int b:{1,2,5,7,8,11,16,23,24,27,31,32})for(int n:{b,1007+b,8192+b,32799,131067}){
    int stride=n+5,rows=b*32,pad=(n+7)&-8,start=n-b;
    stripe_pack<<<dim3((n+255)/256,8),256>>>(c.global,pack,n,pad);
    fill_scores<<<dim3((stride+255)/256,rows),256>>>(s,start,stride);
    attention_values<<<rows,256>>>(r,s,c,start,stride);
    CU(cudaMemset(o,255,(b*Q+32)*4));
    striped_values(o,s,pack,start,stride,rows,pad);
    vector<u32> x(b*Q),y(b*Q+32);
    CU(cudaMemcpy(x.data(),r,x.size()*4,cudaMemcpyDeviceToHost));CU(cudaMemcpy(y.data(),o,y.size()*4,cudaMemcpyDeviceToHost));
    for(int j=0;j<b*Q+32;j++)if(j<b*Q ? x[j]!=y[j] || (y[j]&0x7f800000)==0x7f800000 : y[j]!=0xffffffff){
        cerr<<"FAIL B="<<b<<" n="<<n<<" offset="<<j<<endl;return 1;
    }
    tests++;
  }
  cout<<"PASS "<<tests<<" exact value tiles with masked tails and output guards"<<endl;
}
