#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct Tap {int i;float x,y;};
struct Geometry{
    int w,h,n,s;bool wid,bid;
    std::vector<Tap> W,B;
    Geometry(int width,int height,int sub,const float* inter,const float* blur):w(width),h(height),n(w*h),s(sub),wid(!inter),bid(!blur){
        auto fill=[&](const float* a,int count,std::vector<Tap>& out){
            if(!a)return;
            out.resize(count);
            for(int i=0;i<count;i++){
                float xf=std::clamp(a[2*i],0.f,(float)w-1),yf=std::clamp(a[2*i+1],0.f,(float)h-1);
                int x=std::min((int)xf,w-2),y=std::min((int)yf,h-2);
                out[i]={y*w+x,xf-x,yf-y};
            }
        };
        fill(inter,n,W);fill(blur,n*s,B);
    }
    inline float sample(const float* v,const Tap& t,int c)const{
        const int i=3*t.i+c;
        return (1-t.y)*((1-t.x)*v[i]+t.x*v[i+3])+t.y*((1-t.x)*v[i+3*w]+t.x*v[i+3*w+3]);
    }
    inline void splat(float* v,const Tap& t,int c,float val)const{
        const int i=3*t.i+c;float u=(1-t.y)*val,b=t.y*val;
        v[i]+=(1-t.x)*u;v[i+3]+=t.x*u;v[i+3*w]+=(1-t.x)*b;v[i+3*w+3]+=t.x*b;
    }
    inline int site(int i)const{return (i%w%2)+(i/w%2);}
    void forward(const float* in,float* out,float* tmp)const{
        const float* field=in;
        if(!wid){for(int i=0;i<n;++i)for(int c=0;c<3;c++)tmp[3*i+c]=sample(in,W[i],c);field=tmp;}
        if(bid){for(int i=0;i<n;i++)out[i]=field[3*i+site(i)];return;}
        std::fill(out,out+n,0.f);
        for(int j=0;j<s;j++)for(int i=0;i<n;i++)out[i]+=sample(field,B[j*n+i],site(i))*(1.f/s);
    }
    void transpose(const float* in,float* out,float* tmp)const{
        float* v=wid?out:tmp;
        if(!wid)std::fill(tmp,tmp+3*n,0.f);
        if(bid){for(int i=0;i<n;i++)v[3*i+site(i)]+=in[i];}
        else {for(int j=0;j<s;j++)for(int i=0;i<n;i++)splat(v,B[j*n+i],site(i),in[i]*(1.f/s));}
        if(!wid)for(int i=0;i<n;i++)for(int c=0;c<3;c++)splat(out,W[i],c,tmp[3*i+c]);
    }
};
extern "C" void* create_map(int w,int h,int s,const float* m,const float* b){return new Geometry(w,h,s,m,b);}
extern "C" void free_map(void* p){delete static_cast<Geometry*>(p);}
extern "C" void project_raw(Geometry* g,const float* x,float* y){std::vector<float> tmp(3*g->n);g->forward(x,y,tmp.data());}
extern "C" void adjoint_raw(Geometry* g,const float* y,float* x){std::vector<float> tmp(3*g->n);std::fill(x,x+3*g->n,0.f);g->transpose(y,x,tmp.data());}
extern "C" void steps(Geometry** maps,int k,const float* x0,const float* obs,const float* omega,float* results){
    const int n=maps[0]->n;
    std::vector<float> tmp(3*n),y(n),res(n),b(3*n),cov(3*n),delta(3*n),grad(3*n),pre(3*n);
    for(int i=0;i<k;i++){
        maps[i]->forward(x0,y.data(),tmp.data());
        for(int j=0;j<n;j++)res[j]=omega[i*n+j]*(obs[i*n+j]-y[j]);
        maps[i]->transpose(res.data(),b.data(),tmp.data());maps[i]->transpose(omega+i*n,cov.data(),tmp.data());
    }
    int out=0;
    for(float lambda:{.75f,3.f}){
        for(int j=0;j<3*n;j++){pre[j]=1.f/(cov[j]+lambda);delta[j]=pre[j]*b[j];}
        std::memcpy(results+out++*3*n,delta.data(),3*n*sizeof(float));
        for(int iter=1;iter<3;iter++){
            for(int j=0;j<3*n;j++)grad[j]=b[j]-lambda*delta[j];
            for(int i=0;i<k;i++){
                maps[i]->forward(delta.data(),y.data(),tmp.data());
                for(int j=0;j<n;j++)res[j]=-omega[i*n+j]*y[j];
                maps[i]->transpose(res.data(),grad.data(),tmp.data());
            }
            for(int j=0;j<3*n;j++)delta[j]+=pre[j]*grad[j];
        }
        std::memcpy(results+out++*3*n,delta.data(),3*n*sizeof(float));
    }
}
extern "C" void scores(int n,const float* x0,const uint8_t* gt,const float* delta,double* out){
    const float alphas[3]={.25f,.60f,1.f};
    for(int m=0;m<4;m++)for(int s=0;s<3;s++){
        double total=0.;
        for(int i=0;i<n;i++){
            const float p=std::clamp(std::nearbyint(x0[i]+alphas[s]*delta[m*n+i]),0.f,255.f);
            const float d=p-gt[i];total+=d*d;
        }
        out[3*m+s]=10.*std::log10(255.*255.*n/std::max(total,1e-10));
    }
}
