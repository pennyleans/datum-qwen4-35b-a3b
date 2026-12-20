/* Replay real cold expert transfers from page-locked host memory. */
typedef unsigned char u8;
typedef unsigned int u32;
typedef u32 vec __attribute__((ext_vector_type(4)));
extern "C" __attribute__((global)) void refill(const vec *src,vec *dst,const u8 *pairs,int n) {
    int i=__nvvm_read_ptx_sreg_ctaid_y();
    int j=256*__nvvm_read_ptx_sreg_ctaid_x()+__nvvm_read_ptx_sreg_tid_x();
    if(j<n) dst[n*(int)pairs[2*i+1]+j]=src[n*(int)pairs[2*i]+j];
}
