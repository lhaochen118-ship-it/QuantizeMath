// RC93 little-endian, batch one, CPU with AVX2/FMA. Never unpack a dense weight matrix.
#include <immintrin.h>
#include <cstring>
#include <cstdint>
#include <vector>

extern "C" void dense(int m,int d,const float *w,const float *x,float *y){
    for(int i=0;i<m;i++){
        float s=0;
        for(int j=0;j<d;j++) s+=w[i*d+j]*x[j];
        y[i]=s;
    }
}

extern "C" void packed(int m,int d,const unsigned char *buf,const float *bank,
                       const float *x,float *y,int fast){
    int g=d/32,n=g*m;
    const auto *scale=buf+15,*meta=scale+2*n,*q=meta+(5*n+7)/8;
    std::vector<float> a(4*d);
    dense(128,32,bank,x,a.data());
    for(int j=1;j<g;j++) dense(128,32,bank,x+j*32,a.data()+128*j);
    auto shifts=_mm256_setr_epi32(0,3,6,9,12,15,18,21);
    for(int i=0;i<m;i++){
        float sum=0;
        for(int j=0;j<g;j++){
            int k=i*g+j,p=5*k/8;
            int tag=((meta[p]|(meta[p+1]<<8))>>(5*k%8))&31;
            const float *v=a.data()+128*j+32*(tag>>3);
            _Float16 h;
            std::memcpy(&h,scale+2*k,2);
            float s=0;
            __m256 acc=_mm256_setzero_ps();
            for(int z=0;z<4;z++){
                const auto *r=q+12*k+3*z;
                int word=r[0]|(r[1]<<8)|(r[2]<<16);
                if(fast){
                    auto idx=_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(word),shifts),_mm256_set1_epi32(7));
                    auto val=_mm256_cvtepi32_ps(_mm256_sub_epi32(idx,_mm256_set1_epi32(tag&7)));
                    acc=_mm256_fmadd_ps(val,_mm256_loadu_ps(v+8*z),acc);
                }else{
                    for(int l=0;l<8;l++) s+=(((word>>(3*l))&7)-(tag&7))*v[8*z+l];
                }
            }
            if(fast){
                auto u=_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1));
                u=_mm_hadd_ps(u,u);
                s=_mm_cvtss_f32(_mm_hadd_ps(u,u));
            }
            sum+=float(h)*s;
        }
        y[i]=sum;
    }
}
