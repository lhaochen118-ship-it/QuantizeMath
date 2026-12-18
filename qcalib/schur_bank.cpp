// Encoder-only kernel. Inputs have contiguous rows, one block of 32 columns.
// Restore ordinary decoder coordinates before propagating the block residual.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

extern "C" void select32(int rows, int bits, int count, const double *x,
    const double *rot, const double *c, const double *pivots,
    const int *ids, const double *clip, double *error, double *best,
    double *scale, uint8_t *meta, uint8_t *codes) {
    constexpr int n=32;
    const int k=(1<<bits)-1;
    for(int r=0; r<rows; ++r) {
        best[r]=std::numeric_limits<double>::infinity();
        double v[n], y[n], recovered[n];
        uint8_t q[n];
        int last=-1;
        double lo=0,hi=0;
        for(int a=0;a<count;++a) {
            const int id=ids[a];
            const double *R=rot+id*n*n, *C=c+id*n*n, *P=pivots+id*n;
            if(id!=last) {
                lo=hi=0;
                for(int i=0;i<n;++i) {
                    double t=0;
                    if(id<4) t=x[r*n+i]*R[i*n+i];
                    else for(int j=0;j<n;++j) t+=x[r*n+j]*R[i*n+j];
                    v[i]=t;
                    lo=std::min(lo,t);
                    hi=std::max(hi,t);
                }
                last=id;
            }
            const double s=static_cast<_Float16>(std::max(0x1p-24,(hi-lo)*(clip[a]/k)));
            if(!std::isfinite(s)) continue;
            const int z=std::clamp(int(std::nearbyint(-lo*clip[a]/s)),0,k);
            std::copy(v,v+n,y);
            double cost=0;
            for(int i=0;i<n;++i) {
                q[i]=std::clamp(std::nearbyint(y[i]/s)+z,0.,double(k));
                recovered[i]=(q[i]-z)*s;
                const double e=recovered[i]-y[i];
                cost+=P[i]*e*e;
                for(int j=i+1;j<n;++j) y[j]+=e*C[i*n+j];
            }
            if(cost>=best[r]) continue;
            best[r]=cost;
            scale[r]=s;
            meta[r]=z+(id<<bits);
            std::copy(q,q+n,codes+r*n);
            double *out=error+r*n;
            if(id<4) {
                for(int j=0;j<n;++j) out[j]=recovered[j]*R[j*n+j]-x[r*n+j];
            } else {
                std::fill(out,out+n,0.);
                for(int i=0;i<n;++i)
                    for(int j=0;j<n;++j) out[j]+=recovered[i]*R[i*n+j];
                for(int j=0;j<n;++j) out[j]-=x[r*n+j];
            }
        }
    }
}
