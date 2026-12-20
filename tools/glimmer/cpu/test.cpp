#include "law.hpp"

static u32 seed=47;
static unsigned next_u32() {
    seed=1664525u*seed+1013904223u;
    return seed;
}
static float sample() {return (int(next_u32()>>16)-32768)*0x1p-13f;}

static void projections(int k) {
    constexpr int rows=11;
    int ng=k/256;
    vector<u8> p(rows*k/2);
    vector<u16> s(rows*ng),o(rows*ng);
    for (auto &x:p) x=u8(next_u32()>>16);
    for (auto &x:s) x=half_bits(fabsf(sample())*0.1f);
    for (auto &x:o) x=half_bits(sample()-8);
    Matrix w{p.data(),s.data(),o.data(),rows,k};
    Activation a[tile];
    vector<float> x(k);
    for (int t=0;t<tile;t++) {
        for (auto &v:x) v=t==0?0.f:sample();
        a[t].encode(x.data(),k);
    }
    float y[tile*rows],one[rows];
    project(w,a,y,tile);
    for (int t=0;t<tile;t++) {
        project(w,a+t,one,1);
        need(memcmp(one,y+t*rows,sizeof(one))==0,"projection depends on batch");
        for (int r=0;r<rows;r++) {
            float z[4]={};
            for (int g=0;g<ng;g++) {
                int i=r*ng+g;
                int d=scalar_dot(p.data()+128*i,a[t].code+256*g);
                z[g%4]+=(float(d)+float(a[t].sum[g])*df_half_to_f32(o[i]))*df_half_to_f32(s[i]);
            }
            float ref=((z[0]+z[2])+(z[1]+z[3]))*a[t].scale;
            need(memcmp(&ref,&one[r],4)==0,"projection differs from scalar");
        }
    }
    if (k==E) {
        lookup(w,2,x.data());
        norm(x.data(),x.data(),nullptr,1e-5f,false,false,1);
        cout<<sha(x.data(),4*E)<<"\n";
    }
    gate(y,y,tile*rows,true);
    headcap(y,tile*rows);
    cout<<sha(y,sizeof(y))<<"\n";
}

static void attention(bool local) {
    Cache c(local,WINDOW+1);
    float q[Q],k[K],v[K],out[Q];
    vector<float> scores;
    Angles a;
    const int n=local?WINDOW+1:279;
    for (int i=0;i<n;i++) {
        for (float &f:k) f=sample();
        for (float &f:v) f=sample();
        a.set(i);
        a.rotate(k,2,1.f,local);
        c.store(i,k,v);
        if (!i || i==n-1) {
            for (float &f:q) f=sample();
            a.rotate(q,32,3.87f,local);
            c.attend(i,q,out,scores);
            for (int j=0;j<Q;j++) {
                need(isfinite(out[j]),"bad attention");
                if (!i) need(out[j]==c.at(0,K+((j/D)/16)*D+j%D),"singleton GQA");
            }
            cout<<sha(out,sizeof(out))<<"\n";
        }
    }
    if (local) {
        need(scores.size()==WINDOW,"window length");
        need(c.at(0,K)==widen(bf_bits(v[0])),"ring overwrite");
    } else {
        Block4 block;
        float z[32]={};
        block.encode(z);
        need(block.scale==1&&block.at(31)==0,"zero group");
        for (int j=0;j<32;j++) z[j]=float(j%16)-1.5f;
        block.encode(z);
        for (int j=0;j<32;j++) need(block.at(j)==z[j],"offset/nibble order");
    }
}

int main() try {
    need(fesetround(FE_TONEAREST)==0,"rounding");
    for (int i=0;i<65536;i++) if ((i&0x7c00)!=0x7c00)
        need(half_bits(df_half_to_f32(i))==i,"half round trip");
    u8 p[128];memset(p,255,sizeof(p));
    int8_t x[256];
    for (int sign:{-1,1}) {
        memset(x,sign*127,sizeof(x));
        need(dot256(p,x)==sign*256*15*127,"dot range");
    }
    projections(E);projections(Q);projections(F);
    attention(false);attention(true);
    return 0;
} catch (const exception &e) {cerr<<e.what()<<endl;return 1;}
