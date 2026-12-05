#include "dual.cpp"
extern "C" void inner_mix(void* v,const uint8_t* src,const int16_t* w0,const int32_t* b0,const uint8_t* t0,
                            const int16_t* w1,const int32_t* b1,const uint8_t* t1,uint8_t* out){
    Hybrid& h=*static_cast<Hybrid*>(v);h.isp.decode(src);h.isp.wiener(125);h.classify(125);
    h.isp.pad(h.isp.filtered.data());h.isp.demosaic<false>(h.smooth.data());h.isp.prepare_cells();
    for(int k=0;k<2;k++){
        h.isp.regression<5>(true,k?w1:w0,k?b1:b0,h.learned.data());
        const uint8_t* table=k?t1:t0;
        for(int y=0;y<H;++y)for(int x=0;x<W;++x){
            int a=table[h.code[(y/2)*CW+x/2]],i=3*(y*W+x);
            for(int c=0;c<3;c++){
                int expert=(a*h.learned[i+c]+(64-a)*h.smooth[i+c]+32)>>6;
                out[i+c]=k?(3*out[i+c]+13*expert+8)>>4:expert;
            }
        }
    }
}
