#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

extern "C" void coset32(int rows, const double* x, const double* C, const double* P,
                        const double* shifts, double* error, double* cost, double* scale,
                        uint8_t* meta, uint8_t* codes) {
    for (int r=0;r<rows;++r) {
        const double* row=x+r*32;
        double lo=0,hi=0;
        for(int j=0;j<32;++j) {
            lo=std::min(lo,row[j]);
            hi=std::max(hi,row[j]);
        }
        cost[r]=std::numeric_limits<double>::infinity();
        for(int id=0;id<4;++id) for(double a:{.9,1.}) {
            const double s=static_cast<_Float16>(std::max(0x1p-24,(hi-lo)*(a/7)));
            if(!std::isfinite(s)) continue;
            const int z=std::clamp(int(std::nearbyint(-lo*a/s)),0,7);
            double y[32], e[32], score=0.;
            uint8_t q[32];
            std::copy(row,row+32,y);
            for(int j=0;j<32;++j) {
                const double t=shifts[32*id+j];
                q[j]=std::clamp(std::nearbyint(y[j]/s-t)+z,0.,7.);
                const double v=(q[j]-z+t)*s;
                e[j]=v-row[j];
                double innovation=v-y[j];
                score+=innovation*innovation*P[j];
                for(int l=j+1;l<32;++l) y[l]+=innovation*C[j*32+l];
            }
            if(score>=cost[r]) continue;
            cost[r]=score;
            scale[r]=s;
            meta[r]=z+8*id;
            std::copy(q,q+32,codes+32*r);
            std::copy(e,e+32,error+32*r);
        }
    }
}
