#include "hybrid.cpp"
extern "C" int selected(void* v,const uint8_t* src,const double* score,double intercept,
                          const int16_t* w0,const int32_t* b0,const uint8_t* table0,
                          const int16_t* w1,const int32_t* b1,const uint8_t* table1,uint8_t* out){
    Hybrid& h=*static_cast<Hybrid*>(v);h.isp.decode(src);h.isp.wiener(125);h.classify(125);
    int histogram[72]={};
    for(auto k:h.code)histogram[k%72]++;
    double response=intercept*CW*CH;
    for(int k=0;k<72;k++)response+=histogram[k]*score[k];
    const bool use_old=response>=0;
    h.isp.pad(h.isp.filtered.data());h.isp.demosaic<false>(h.smooth.data());h.isp.prepare_cells();
    h.isp.regression<5>(true,use_old?w0:w1,use_old?b0:b1,h.learned.data());
    const uint8_t* table=use_old?table0:table1;
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        int alpha=table[h.code[(y/2)*CW+x/2]],i=3*(y*W+x);
        for(int c=0;c<3;c++)out[i+c]=(alpha*h.learned[i+c]+(64-alpha)*h.smooth[i+c]+32)>>6;
    }
    return use_old?0:1;
}
