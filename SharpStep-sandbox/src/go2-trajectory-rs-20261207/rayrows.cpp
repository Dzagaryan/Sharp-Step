#include "../../control_gs/scene.cpp"
extern "C" void rayrows(int h,int w,const double* lens,const double* poses,const double* rots,const double* bounds,const double* boxes,const unsigned char* atlas,int tile,float* rgb,float* depth,unsigned char* ids){
    for(int y=0;y<h;++y){
        double k[]={lens[0],lens[1],lens[2],lens[3]-y};
        scene_image(1,w,k,poses+3*y,rots+9*y,bounds,boxes,atlas,tile,rgb+3*y*w,depth+y*w,ids+y*w);
    }
}
