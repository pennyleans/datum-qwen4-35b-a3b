// Exercise the same plane loads and byte permutations through CPU emulation.
#define DF_TIER_NIBBLE 1
#include "df_fwd_emu.cpp"

static unsigned char code(int x) { return (x+7)^128; }
int main(){
    alignas(16) u32 data[29]={};
    u8 *blk=reinterpret_cast<u8*>(data);
    int tested=0;
    for(int lo=0;lo<243;lo++)for(int hi=0;hi<243;hi++){
        for(int i=0;i<51;i++){
            blk[12+i]=code((lo+37*i)%243);
            blk[64+i]=code((hi+83*i)%243);
        }
        // Each last byte has one real trit and four zero weights.
        blk[63]=code(120+lo%3);
        blk[115]=code(120+hi%3);
        for(int j=0;j<8;j++){
            u32 a[4],b[4],ra[4],rb[4];
            gt_digits(1002,blk,j,a,b,2);
            gt_digits(1002,blk,j,ra,rb,1);
            if(memcmp(a,ra,sizeof(a))||memcmp(b,rb,sizeof(b)))return 1;
            for(int k=0;k<32;k++){
                int i=j*32+k;
                int l=(blk[12+i/5]^128)-7,h=(blk[64+i/5]^128)-7;
                for(int p=0;p<i%5;p++){l/=3;h/=3;}
                int d=int(((k<16?a:b)[(k%16)/4]>>(8*(k%4)))&255u);
                if(d!=l%3+3*(h%3))return 2;
                tested++;
            }
        }
    }
    printf("byte_pairs=59049 runs=472392 digits=%d\n",tested);
}
