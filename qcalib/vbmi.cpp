#include "packed_gemv.cpp"
// External caller validates the RC93 layout and dimensions before dispatch.
extern "C" void vbmi(int m,int d,const unsigned char *buf,const float *bank,
                       const float *x,float *y,int){
    int g=d/32,n=g*m;
    const auto *scale=buf+15,*meta=scale+2*n,*q=meta+(5*n+7)/8;
    std::vector<float> a(4*d);
    for(int j=0;j<g;j++) dense(128,32,bank,x+j*32,a.data()+128*j);
    auto pick=_mm256_setr_epi8(0,1,2,-1,-1,-1,-1,-1,3,4,5,-1,-1,-1,-1,-1,
                            6,7,8,-1,-1,-1,-1,-1,9,10,11,-1,-1,-1,-1,-1);
    auto shift=_mm256_set1_epi64x(0x15120f0c09060300LL);
    for(int i=0;i<m;i++){
        __m512 s0=_mm512_setzero_ps(),s1=s0;
        for(int j=0;j<g;j++){
            const int k=i*g+j,p=5*k/8;
            const int tag=((meta[p]|(meta[p+1]<<8))>>(5*k%8))&31;
            const float *v=a.data()+128*j+32*(tag>>3);
            _Float16 h;
            std::memcpy(&h,scale+2*k,2);
            auto b=_mm_maskz_loadu_epi32(7,q+12*k);
            auto t=_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(b),pick);
            auto val=_mm256_multishift_epi64_epi8(shift,t);
            val=_mm256_sub_epi8(_mm256_and_si256(val,_mm256_set1_epi8(7)),_mm256_set1_epi8(tag&7));
            auto lo=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(val)));
            auto hi=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(val,1)));
            auto f=_mm512_set1_ps(float(h));
            s0=_mm512_fmadd_ps(lo*f,_mm512_loadu_ps(v),s0);
            s1=_mm512_fmadd_ps(hi*f,_mm512_loadu_ps(v+16),s1);
        }
        y[i]=_mm512_reduce_add_ps(s0+s1);
    }
}
