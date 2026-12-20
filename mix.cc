#include <algorithm>
#include <stdint.h>
extern "C" void merge(const uint8_t* src,const uint8_t* rgba,uint8_t* dst,int n){
    #pragma omp parallel for num_threads(4) schedule(static)
    for(int i=0;i<n;++i){
        int a=rgba[4*i+3];
        for(int j=0;j<3;++j)dst[3*i+j]=std::min(255, int(rgba[4*i+j])+(a*src[3*i+j]+127)/255);
    }
}
