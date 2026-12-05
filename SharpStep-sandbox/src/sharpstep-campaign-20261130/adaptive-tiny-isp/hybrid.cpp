#include "../mosaic-fusion/tiny-isp/isp.cpp"
#include <vector>

struct Hybrid {
    Workspace isp;
    std::array<uint8_t, N*3> smooth{}, learned{};
    std::array<uint16_t, CW*CH> code{};
    void classify(float dose) {
        const float scale=255.f/dose, read=9.f*scale*scale;
        int nflat=0;
        for(int cy=0;cy<CH;++cy)for(int cx=0;cx<CW;++cx){
            float mean[4],ratio=0;
            for(int j=0;j<4;++j){
                int total=0,square=0;
                for(int h=-2;h<=2;++h){
                    int ix=(2*refl(cy+h,CH)+j/2)*W+2*cx+j%2;
                    total+=isp.sums[ix];square+=isp.squares[ix];
                }
                float m=total*(1.f/400);mean[j]=m;
                float var=std::max(0.f,square*(1.f/6400)-m*m);
                ratio+=var/std::max(1.f,m*scale+read);
            }
            ratio*=.25f;
            int k=(ratio>1.10f)+(ratio>1.35f)+(ratio>1.80f)+(ratio>2.7f)+(ratio>5.f)+(ratio>12.f)+(ratio>30.f);
            float lum=(mean[0]+mean[1]+mean[2]+mean[3])*.25f;
            float green=(mean[1]+mean[2])*.5f;
            float chroma=(std::abs(mean[0]-green)+std::abs(mean[3]-green))/(lum+20.f);
            int l=(lum>55)+(lum>125),c=(chroma>.24f)+(chroma>.65f);
            code[cy*CW+cx]=k+8*(l+3*c);
            nflat+=ratio<1.6f;
        }
        float flat=(float)nflat/(CW*CH);
        int global=(flat>.28f)+(flat>.55f)+(flat>.75f);
        for(auto& k:code)k+=72*global;
    }
};
extern "C" void* new_hybrid(){return new Hybrid;}
extern "C" void del_hybrid(void* v){delete static_cast<Hybrid*>(v);}
extern "C" void codes(void* v,const uint8_t* src,uint16_t* out){
    Hybrid& h=*static_cast<Hybrid*>(v);h.isp.decode(src);h.isp.wiener(125);h.classify(125);std::memcpy(out,h.code.data(),CW*CH*2);
}
// All look-up tables take the full measured code as address, including global fixed mixtures.
extern "C" void fused(void* v,const uint8_t* src,const int16_t* coeff,const int32_t* bias,const uint8_t* table,bool conditional,uint8_t* out){
    Hybrid& h=*static_cast<Hybrid*>(v);h.isp.decode(src);h.isp.wiener(125);h.isp.pad(h.isp.filtered.data());h.isp.demosaic<false>(h.smooth.data());
    h.isp.prepare_cells();h.isp.regression<5>(true,coeff,bias,h.learned.data());
    if(conditional)h.classify(125);
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        int alpha=table[conditional?h.code[(y/2)*CW+x/2]:0],i=3*(y*W+x);
        for(int c=0;c<3;++c)out[i+c]=(alpha*h.learned[i+c]+(64-alpha)*h.smooth[i+c]+32)>>6;
    }
}
