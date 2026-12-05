#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// Unnormalized Hadamard, H(H(x)) = 8x. The independent group axis has size eight.
static inline void walsh(float *v) {
    for (int n=1;n<8;n*=2) {
        for (int j=0;j<8;j+=2*n) for (int k=0;k<n;k++) {
            float a=v[j+k], b=v[j+k+n]; v[j+k]=a+b; v[j+k+n]=a-b;
        }
    }
}

struct Filter {
    int h,w,c,ny,nx,dim;
    float basis[8][8],taper[8][8];
    float sigma;
    Filter(int height,int width,int chans,float s):h(height),w(width),c(chans),ny((h-8)/2+1),nx((w-8)/2+1),dim(64*c),sigma(s) {
        for(int i=0;i<8;i++) for(int j=0;j<8;j++) {
            basis[i][j]=(i==0?std::sqrt(1.f/8.f):.5f)*std::cos(3.14159265358979*(j+.5)*i/8.);
            taper[i][j]=(.25f+.75f*std::sin(3.14159265358979*(i+.5)/8.))*(.25f+.75f*std::sin(3.14159265358979*(j+.5)/8.));
        }
    }
    void coefficients(const float* im,std::vector<float>& tab) const {
        for(int by=0;by<ny;by++) for(int bx=0;bx<nx;bx++) for(int ch=0;ch<c;ch++) {
            float tmp[8][8]; int pos=(by*nx+bx)*dim+64*ch;
            for(int y=0;y<8;y++) for(int u=0;u<8;u++) {
                float sum=0; for(int x=0;x<8;x++) sum+=im[((2*by+y)*w+2*bx+x)*c+ch]*basis[u][x];
                tmp[y][u]=sum;
            }
            for(int v=0;v<8;v++) for(int u=0;u<8;u++) {
                float sum=0;for(int y=0;y<8;y++) sum+=basis[v][y]*tmp[y][u];tab[pos+8*v+u]=sum;
            }
        }
    }
    std::array<int,8> match(const std::vector<float>& guide,int by,int bx) const {
        std::array<int,8> ids{}; std::array<float,8> cost; cost.fill(1e30f);
        int self=by*nx+bx;ids[0]=self;cost[0]=-1;
        const float* ref=&guide[self*dim];
        for(int y=std::max(0,by-4);y<=std::min(ny-1,by+4);y++) for(int x=std::max(0,bx-4);x<=std::min(nx-1,bx+4);x++) {
            int id=y*nx+x; if(id==self)continue;
            const float* alt=&guide[id*dim];
            float score=0;for(int k=0;k<dim;k++) {float d=alt[k]-ref[k];score+=d*d;}
            if(score<cost[7]) {
                int j=7;while(j>1 && score<cost[j-1]) {cost[j]=cost[j-1];ids[j]=ids[j-1];j--;}
                cost[j]=score;ids[j]=id;
            }
        }
        return ids;
    }
    void stage(const std::vector<float>& raw,const std::vector<float>& guide,bool wiener,float* dst) const {
        std::vector<float> count(h*w,0),group(8*dim);
        std::fill(dst,dst+h*w*c,0);
        const float sigma2=8*sigma*sigma, threshold=2.7f*std::sqrt(sigma2);
        // Add last anchor when the regular 4px lattice misses the image boundary.
        for(int ay=0;ay<ny+1;ay+=2)for(int ax=0;ax<nx+1;ax+=2) {
            int by=std::min(ny-1,ay), bx=std::min(nx-1,ax);
            auto ids=match(guide,by,bx);
            float energy=0;
            for(int k=0;k<dim;k++) {
                float noisy[8],pilot[8];
                for(int j=0;j<8;j++){noisy[j]=raw[ids[j]*dim+k];if(wiener)pilot[j]=guide[ids[j]*dim+k];}
                walsh(noisy);if(wiener)walsh(pilot);
                for(int j=0;j<8;j++){
                    float a;
                    if(wiener){float v=pilot[j]*pilot[j];a=v/(v+sigma2);}
                    else a=std::fabs(noisy[j])>=threshold?1.f:0.f;
                    energy+=a*a;noisy[j]*=a*.125f;
                }
                walsh(noisy);for(int j=0;j<8;j++)group[j*dim+k]=noisy[j];
            }
            float weight=1.f/std::max(energy,1.f);
            for(int j=0;j<8;j++) {
                int top=2*(ids[j]/nx), left=2*(ids[j]%nx);
                for(int y=0;y<8;y++)for(int x=0;x<8;x++)count[(top+y)*w+left+x]+=weight*taper[y][x];
                for(int ch=0;ch<c;ch++) {
                    const float *coef=&group[j*dim+64*ch];float tmp[8][8];
                    for(int y=0;y<8;y++)for(int u=0;u<8;u++) {
                        float sum=0;for(int v=0;v<8;v++)sum+=basis[v][y]*coef[v*8+u];tmp[y][u]=sum;
                    }
                    for(int y=0;y<8;y++)for(int x=0;x<8;x++){
                        float sum=0;for(int u=0;u<8;u++)sum+=basis[u][x]*tmp[y][u];
                        dst[((top+y)*w+left+x)*c+ch]+=sum*weight*taper[y][x];
                    }
                }
            }
        }
        for(int i=0;i<h*w;i++)for(int ch=0;ch<c;ch++)dst[i*c+ch]/=std::max(count[i],1e-20f);
    }
};
extern "C" int run(const float* raw,float* out,int h,int w,int c,float sigma){
    if(h<16||w<16||h%2||w%2||c<1||c>4||sigma<=0)return 1;
    Filter f(h,w,c,sigma);std::vector<float> spectrum(f.nx*f.ny*f.dim),guide(spectrum.size()),pilot(h*w*c);
    f.coefficients(raw,spectrum);f.stage(spectrum,spectrum,false,pilot.data());f.coefficients(pilot.data(),guide);
    f.stage(spectrum,guide,true,out);return 0;
}
