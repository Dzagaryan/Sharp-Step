#include <algorithm>
#include <cstdint>
extern "C" void blend(const uint8_t* color,const uint8_t* source,const uint8_t* filtered,const uint8_t* smooth,const uint8_t* warped,const uint8_t* valid,uint8_t* out,int n) {
    for (int i=0;i<n;i++) {
        const auto* pixel=color+3*i;
        int mx=std::max({pixel[0],pixel[1],pixel[2]}),mn=std::min({pixel[0],pixel[1],pixel[2]});
        int difference=std::abs(int(smooth[i])-int(warped[2*i+1]));
        int quality=valid[i] && mx-mn<36 ? std::max(0,12-difference) : 0;
        int residual=int(source[i])+int(warped[2*i])-2*int(filtered[i]);
        int delta=residual*quality;
        delta=delta>=0?(delta+24)/48:-((-delta+24)/48);
        delta=std::clamp(delta,-mn,255-mx);
        for (int k=0;k<3;k++) out[3*i+k]=uint8_t(int(pixel[k])+delta);
    }
}
